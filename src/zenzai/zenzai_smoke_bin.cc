// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"
#include "zenzai/zenzai_engine.h"

ABSL_FLAG(std::string, model_path, "", "Path to Zenzai GGUF model.");

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  const std::string model_path = absl::GetFlag(FLAGS_model_path);
  if (model_path.empty()) {
    std::cerr << "Usage: zenzai_smoke_bin --model_path=/path/to/model.gguf\n";
    return 1;
  }

  mozc::zenzai::LlamaZenzaiEngine engine;
  mozc::zenzai::ZenzaiModelOptions opts;
  if (!engine.LoadModel(model_path, opts)) {
    std::cerr << "Failed to load model: " << model_path << "\n";
    return 2;
  }

  std::cout << "Loaded model: " << model_path
            << " (vocab_fp=" << engine.VocabFingerprint() << ")\n";

  // 1. Plain generation
  {
    mozc::zenzai::ZenzaiRequest req;
    req.prompt.reading_hiragana = "きょうはいいてんきですね";
    req.timeout_ms = 5000;
    auto res = engine.Convert(req);
    std::cout << "[plain] ok=" << res.ok << " out='" << res.output_text
              << "' avg_lp=" << res.avg_log_prob
              << " sum_lp=" << res.sum_log_prob
              << " ms=" << res.elapsed_ms
              << " spec_hit=" << res.speculative_hit << "\n";

    mozc::zenzai::ZenzaiScoreRequest sreq;
    sreq.prompt = req.prompt;
    sreq.candidates = {res.output_text};
    sreq.timeout_ms = 5000;
    engine.ResetKvCache();
    const auto sres = engine.ScoreCandidates(sreq);
    if (!res.ok || !sres.ok || !sres.log_probs[0].has_value()) {
      std::cerr << "gen_score_consistency missing output/score!\n";
      return 4;
    }
    const float gen_diff = std::abs(res.sum_log_prob - *sres.log_probs[0]);
    std::cout << "[gen_score_consistency] gen_sum_lp=" << res.sum_log_prob
              << " scored_lp=" << *sres.log_probs[0]
              << " diff=" << gen_diff << "\n";
    if (gen_diff > 0.25f) {
      std::cerr << "Convert sum_log_prob vs ScoreCandidates mismatch!\n";
      return 4;
    }
  }

  // 2. Left + Right context disambiguation (v3)
  {
    mozc::zenzai::ZenzaiRequest req;
    req.prompt.left_context = "川に架かる";
    req.prompt.right_context = "を渡る";
    req.prompt.reading_hiragana = "はし";
    req.timeout_ms = 5000;
    auto res1 = engine.Convert(req);

    mozc::zenzai::ZenzaiRequest req2;
    req2.prompt.left_context = "ご飯を";
    req2.prompt.right_context = "で食べる";
    req2.prompt.reading_hiragana = "はし";
    req2.timeout_ms = 5000;
    auto res2 = engine.Convert(req2);

    std::cout << "[context1_bridge] ok=" << res1.ok << " out='" << res1.output_text
              << "' ms=" << res1.elapsed_ms << "\n";
    std::cout << "[context2_chopsticks] ok=" << res2.ok
              << " out='" << res2.output_text << "' ms=" << res2.elapsed_ms
              << "\n";
  }

  // 3. Speculative hit vs miss
  {
    mozc::zenzai::ZenzaiRequest req;
    req.prompt.left_context = "昨日の";
    req.prompt.reading_hiragana = "かいぎのぎじろく";
    req.timeout_ms = 5000;
    auto base = engine.Convert(req);
    std::cout << "[spec_base] ok=" << base.ok << " out='" << base.output_text
              << "' ms=" << base.elapsed_ms << "\n";

    req.draft_text = base.output_text;
    auto hit = engine.Convert(req);
    std::cout << "[spec_hit] ok=" << hit.ok << " out='" << hit.output_text
              << "' ms=" << hit.elapsed_ms << " spec_hit=" << hit.speculative_hit
              << "\n";

    req.draft_text = "会議の義治六";
    auto miss = engine.Convert(req);
    std::cout << "[spec_miss] ok=" << miss.ok << " out='" << miss.output_text
              << "' ms=" << miss.elapsed_ms
              << " spec_hit=" << miss.speculative_hit << "\n";
  }

  // 4. Personal N-gram instant boost test
  {
    mozc::zenzai::PersonalNgramModel ngram;
    mozc::zenzai::PromptInput p;
    p.reading_hiragana = "きかい";
    const std::string prompt_str = mozc::zenzai::BuildZenzaiPrompt(p);
    const auto ctx_toks = engine.Tokenize(prompt_str, true, true);
    const auto out_toks = engine.Tokenize("奇怪", false, false);
    const uint64_t rhash = mozc::zenzai::PersonalNgramModel::ComputeReadingHash(
        mozc::zenzai::ReadingToKatakana(p.reading_hiragana));

    mozc::zenzai::ZenzaiRequest req;
    req.prompt = p;
    req.timeout_ms = 5000;
    auto before = engine.Convert(req);

    mozc::zenzai::PersonalNgramModel::TrainConfig tcfg;
    tcfg.instant_mode = true;
    tcfg.instant_boost = 8.0f;
    ngram.TrainOnTokens(ctx_toks, out_toks, rhash, tcfg);

    req.personal_ngram = &ngram;
    req.personalization_scale = 2.0f;
    auto after = engine.Convert(req);

    ngram.RevertLastTrainStep();
    auto reverted = engine.Convert(req);

    std::cout << "[personal] before='" << before.output_text
              << "' after_boost='" << after.output_text
              << "' after_revert='" << reverted.output_text << "'\n";
  }

  // 5. Batch ScoreCandidates benchmarks + prefix-reuse consistency check
  {
    auto run_score_bench = [&](const char* label, const std::string& left_ctx,
                               const std::string& right_ctx,
                               const std::string& reading,
                               const std::vector<std::string>& candidates) {
      mozc::zenzai::ZenzaiScoreRequest sreq;
      sreq.prompt.left_context = left_ctx;
      sreq.prompt.right_context = right_ctx;
      sreq.prompt.reading_hiragana = reading;
      sreq.candidates = candidates;
      sreq.timeout_ms = 5000;
      const auto sres = engine.ScoreCandidates(sreq);
      size_t best_i = 0;
      float best_lp = -1e9f;
      for (size_t i = 0; i < candidates.size(); ++i) {
        if (sres.log_probs[i].has_value() && *sres.log_probs[i] > best_lp) {
          best_lp = *sres.log_probs[i];
          best_i = i;
        }
      }
      std::cout << "[" << label << "] ok=" << sres.ok
                << " scored=" << sres.scored_count << "/" << candidates.size()
                << " ms=" << sres.elapsed_ms << " best='"
                << candidates[best_i] << "' (" << best_lp << ")";
      for (size_t i = 0; i < candidates.size(); ++i) {
        std::cout << " [" << candidates[i] << ":"
                  << (sres.log_probs[i].has_value() ? *sres.log_probs[i]
                                                   : -999.0f)
                  << "]";
      }
      std::cout << "\n";
      return sres;
    };

    const std::vector<std::string> weather_cands = {
        "今日はいい天気ですね",
        "今日は良い天気ですね",
        "教派いい天気ですね",
        "今日は胃胃天気ですね",
    };
    const auto batch_weather = run_score_bench(
        "score_weather", "", "", "きょうはいいてんきですね", weather_cands);

    float max_diff = 0.0f;
    size_t single_best_i = 0;
    float single_best_lp = -1e9f;
    size_t batch_best_i = 0;
    float batch_best_lp = -1e9f;
    for (size_t i = 0; i < weather_cands.size(); ++i) {
      mozc::zenzai::ZenzaiScoreRequest single_req;
      single_req.prompt.reading_hiragana = "きょうはいいてんきですね";
      single_req.candidates = {weather_cands[i]};
      single_req.timeout_ms = 5000;
      engine.ResetKvCache();
      const auto single_res = engine.ScoreCandidates(single_req);
      if (batch_weather.log_probs[i].has_value() &&
          single_res.log_probs[0].has_value()) {
        if (*batch_weather.log_probs[i] > batch_best_lp) {
          batch_best_lp = *batch_weather.log_probs[i];
          batch_best_i = i;
        }
        if (*single_res.log_probs[0] > single_best_lp) {
          single_best_lp = *single_res.log_probs[0];
          single_best_i = i;
        }
        const float diff =
            std::abs(*batch_weather.log_probs[i] - *single_res.log_probs[0]);
        max_diff = std::max(max_diff, diff);
      } else {
        max_diff = 999.0f;
      }
    }
    std::cout << "[score_consistency] max_abs_diff=" << max_diff
              << " batch_best=" << batch_best_i
              << " single_best=" << single_best_i << "\n";
    if (max_diff > 0.25f || batch_best_i != single_best_i) {
      std::cerr << "ScoreCandidates prefix-reuse consistency check failed!\n";
      return 3;
    }

    run_score_bench("score_long24", "", "",
                    "ぶんせつがくぎられたりくぎられなかったりするのですが",
                    {
                        "文節が区切られたり区切られなかったりするのですが",
                        "分節が区切られたり釘られなかったりするのですが",
                        "文節が釘られたり区切られなかったりするのですが",
                        "文説が区切られたり区切られなかったりするのですが",
                    });

    run_score_bench("score_hashi_bridge", "川に架かる", "", "はし",
                    {"端", "橋", "箸"});
    run_score_bench("score_hashi_chopsticks", "ご飯を", "で食べる", "はし",
                    {"端", "橋", "箸"});
    run_score_bench("score_math", "", "",
                    "ごうりゅうがたちょうきかびぶんほうていしき",
                    {
                        "合流形超幾何微分方程式",
                        "合流型超幾何微分方程式",
                        "合流が他長期化微分方程式",
                        "剛竜形超幾何微分方程式",
                    });

    // OOV / Proper noun generation check
    for (const char* oov_reading : {"ずんだもん", "ぼっちざろっく"}) {
      mozc::zenzai::ZenzaiRequest oov_req;
      oov_req.prompt.reading_hiragana = oov_reading;
      oov_req.timeout_ms = 5000;
      const auto oov_res = engine.Convert(oov_req);
      std::cout << "[oov_gen] key='" << oov_reading << "' ok=" << oov_res.ok
                << " out='" << oov_res.output_text
                << "' sum_lp=" << oov_res.sum_log_prob
                << " ms=" << oov_res.elapsed_ms << "\n";
    }
  }

  return 0;
}
