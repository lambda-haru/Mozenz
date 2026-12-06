// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include <iostream>
#include <string>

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
              << "' ms=" << res.elapsed_ms
              << " spec_hit=" << res.speculative_hit << "\n";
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

  return 0;
}
