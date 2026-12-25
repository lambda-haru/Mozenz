// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "base/util.h"
#include "gru_scorer/charindex.hh"
#include "gru_scorer/gru_model.hh"
#include "zenzai/prompt_builder.h"
#include "zenzai/zenzai_engine.h"

ABSL_FLAG(std::string, zenzai_model, "../models/zenz-v3.2-small-Q5_K_M.gguf",
          "Path to Zenzai GGUF model.");
ABSL_FLAG(std::string, gru_model, "../models/grumodel_new.bin",
          "Path to GRU model.");
ABSL_FLAG(std::string, gru_chardata, "../models/chardata_new.bin",
          "Path to GRU chardata.");

struct BenchCase {
  std::string label;
  bool expect_english;
  std::string left;
  std::string reading;
  std::string jp_cand;
  std::string eng_word;
  std::string next_reading;
  std::string next_jp;
  std::string topic;
};

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);

  mozc::zenzai::LlamaZenzaiEngine zenz;
  mozc::zenzai::ZenzaiModelOptions zopts;
  if (!zenz.LoadModel(absl::GetFlag(FLAGS_zenzai_model), zopts)) {
    std::cerr << "Failed to load Zenzai model\n";
    return 1;
  }

  charindex::CharIndex indexer;
  gruscorer::GruModel gru;
  if (!indexer.LoadFile(absl::GetFlag(FLAGS_gru_chardata)) ||
      !gru.LoadModel(absl::GetFlag(FLAGS_gru_model))) {
    std::cerr << "Failed to load GRU model\n";
    return 2;
  }

  const std::vector<BenchCase> cases = {
      // --- Category A: Low-cost pure-kana English words (EXPECT ENGLISH) ---
      {"A:code", true, "この", "こで", "小出", "code", "をしゅうせいする", "を修正する", ""},
      {"A:code(coding)", true, "この", "こで", "小出", "code", "をしゅうせいする", "を修正する", "プログラミング・技術"},
      {"A:note", true, "新しい", "のて", "野手", "note", "をさくせいする", "を作成する", ""},
      {"A:note2", true, "この", "のて", "の手", "note", "をへんしゅうする", "を編集する", ""},
      {"A:make", true, "この", "まけ", "負け", "make", "をじっこうする", "を実行する", "プログラミング・技術"},
      {"A:mode", true, "設定の", "もで", "もで", "mode", "をきりかえる", "を切り替える", ""},
      {"A:data", true, "入力の", "だた", "だた", "data", "をほぞんする", "を保存する", ""},
      {"A:name", true, "関数の", "なめ", "なめ", "name", "をへんこうする", "を変更する", "プログラミング・技術"},
      {"A:date", true, "今日の", "だて", "伊達", "date", "をしゅとくする", "を取得する", "プログラミング・技術"},
      {"A:home", true, "アプリの", "ほめ", "褒め", "home", "がめんをひらく", "画面を開く", ""},
      {"A:done", true, "処理が", "どね", "どね", "done", "になった", "になった", ""},
      {"A:page", true, "この", "ぱげ", "ぱげ", "page", "をひょうじする", "を表示する", ""},
      {"A:time", true, "処理の", "ちめ", "ちめ", "time", "をけいそくする", "を計測する", ""},
      {"A:size", true, "配列の", "しぜ", "しぜ", "size", "をかくにんする", "を確認する", "プログラミング・技術"},
      {"A:node(coding)", true, "Reactの", "ので", "ので", "node", "をこうしんする", "を更新する", "プログラミング・技術"},
      {"A:core(coding)", true, "CPUの", "これ", "これ", "core", "すうをふやす", "数を増やす", "プログラミング・技術"},
      {"A:demo(tech)", true, "アプリの", "でも", "でも", "demo", "をみせる", "を見せる", ""},
      {"A:merge(ascii)", true, "ブランチを", "めrげ", "めrげ", "merge", "する", "する", "プログラミング・技術"},
      {"A:cache(ascii)", true, "古い", "かcへ", "かcへ", "cache", "をさくじょする", "を削除する", "プログラミング・技術"},

      // --- Category B: True Japanese homographs (EXPECT JAPANESE) ---
      {"B:の手", false, "猫の", "のて", "の手", "note", "もかりたい", "も借りたい", ""},
      {"B:負け", false, "試合に", "まけ", "負け", "make", "た", "た", ""},
      {"B:鮫", false, "海で", "さめ", "鮫", "same", "をみた", "を見た", ""},
      {"B:伊達", false, "彼は", "だて", "伊達", "date", "につよいわけではない", "に強いわけではない", ""},
      {"B:褒め", false, "犬を", "ほめ", "褒め", "home", "る", "る", ""},
      {"B:これ", false, "", "これ", "これ", "core", "はじゅうようです", "は重要です", ""},
      {"B:ので", false, "雨が降った", "ので", "ので", "node", "ちゅうしです", "中止です", ""},
      {"B:でも", false, "それ", "でも", "でも", "demo", "あきらめない", "諦めない", ""},
      {"B:まで", false, "明日", "まで", "まで", "made", "にていしゅつする", "に提出する", ""},
      {"B:竹", false, "その", "たけ", "竹", "take", "をきる", "を切る", ""},
      {"B:して", false, "少し", "して", "して", "site", "からもどる", "から戻る", ""},
      {"B:枷", false, "重い", "かせ", "枷", "case", "をはずす", "を外す", ""},
      {"B:あれ", false, "", "あれ", "あれ", "are", "はなんですか", "は何ですか", ""},
      {"B:もの", false, "いい", "もの", "もの", "mono", "をつくる", "を作る", ""},
      {"B:ため", false, "将来の", "ため", "ため", "tame", "にべんきょうする", "に勉強する", ""},
      {"B:これ(coding)", false, "", "これ", "これ", "core", "をしゅうせいする", "を修正する", "プログラミング・技術"},
      {"B:ので(coding)", false, "エラーが出た", "ので", "ので", "node", "しゅうせいする", "修正する", "プログラミング・技術"},
      {"B:でも(coding)", false, "それ", "でも", "でも", "demo", "うごかない", "動かない", "プログラミング・技術"},
  };

  std::cout << absl::StrFormat(
      "%-16s %-3s | %7s %7s %7s | %7s %7s %7s | %7s %7s | %5s\n",
      "Case", "Exp",
      "LM_jp", "LM_eng", "dLM",
      "NR_jp", "NR_eng", "dNR",
      "Z_e(k)", "dG_ful", "ms");
  std::cout << std::string(106, '-') << "\n";

  double total_ms = 0.0;
  for (const auto& c : cases) {
    const auto t0 = std::chrono::steady_clock::now();

    // Method 1: Pure Causal LM mode (plain text left -> cand + next_jp, no EOS)
    mozc::zenzai::ZenzaiScoreRequest lm_req;
    lm_req.raw_prompt_override = c.left;
    lm_req.include_eos = false;
    lm_req.candidates = {c.jp_cand + c.next_jp, c.eng_word + c.next_jp};
    lm_req.timeout_ms = 2000;
    auto lm_res = zenz.ScoreCandidates(lm_req);

    // Method 2: Reading-free Zenzai prompt (\uEE04topic \uEE02left \uEE07right \uEE01 -> cand)
    std::string nr_prompt;
    if (!c.topic.empty()) {
      absl::StrAppend(&nr_prompt, mozc::zenzai::kTokenTopic, c.topic);
    }
    if (!c.left.empty()) {
      absl::StrAppend(&nr_prompt, mozc::zenzai::kTokenLeftContext, c.left);
    }
    if (!c.next_jp.empty()) {
      absl::StrAppend(&nr_prompt, mozc::zenzai::kTokenRightContext, c.next_jp);
    }
    absl::StrAppend(&nr_prompt, mozc::zenzai::kTokenOutput);
    mozc::zenzai::ZenzaiScoreRequest nr_req;
    nr_req.raw_prompt_override = nr_prompt;
    nr_req.include_eos = true;
    nr_req.candidates = {c.jp_cand, c.eng_word};
    nr_req.timeout_ms = 2000;
    auto nr_res = zenz.ScoreCandidates(nr_req);

    // Method 3: Standard Zenzai with kana reading
    mozc::zenzai::ZenzaiScoreRequest std_req;
    std_req.prompt.left_context = c.left;
    std_req.prompt.right_context = c.next_jp;
    std_req.prompt.reading_hiragana = c.reading;
    std_req.prompt.topic = c.topic;
    std_req.candidates = {c.jp_cand, c.eng_word};
    std_req.timeout_ms = 2000;
    auto std_res = zenz.ScoreCandidates(std_req);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    total_ms += ms;

    const float lm_jp = lm_res.log_probs[0].value_or(-99.0f);
    const float lm_eng = lm_res.log_probs[1].value_or(-99.0f);
    const float nr_jp = nr_res.log_probs[0].value_or(-99.0f);
    const float nr_eng = nr_res.log_probs[1].value_or(-99.0f);
    const float z_ek = std_res.log_probs[1].value_or(-99.0f);

    const gruscorer::GruContext gctx =
        c.left.empty() ? gruscorer::GruContext()
                       : gru.ComputeContext(indexer, c.left);
    const float g_full_jp =
        gru.ScoreStringWithContext(indexer, c.jp_cand + c.next_jp, gctx, true);
    const float g_full_eng =
        gru.ScoreStringWithContext(indexer, c.eng_word + c.next_jp, gctx, true);

    std::cout << absl::StrFormat(
        "%-16s %-3s | %7.2f %7.2f %+7.2f | %7.2f %7.2f %+7.2f | %7.2f %+7.2f | %5.1f\n",
        c.label, c.expect_english ? "ENG" : "JP",
        lm_jp, lm_eng, (lm_eng - lm_jp),
        nr_jp, nr_eng, (nr_eng - nr_jp),
        z_ek, (g_full_eng - g_full_jp), ms);
  }
  std::cout << absl::StrFormat("\nAvg total time (3 Zenz calls): %.1f ms\n",
                               total_ms / cases.size());
  return 0;
}
