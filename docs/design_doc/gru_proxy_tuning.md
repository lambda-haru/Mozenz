# GRU Proxy-Tuning 設計メモ（トークン単位 $\Delta_{\text{GRU}}$ ロジット融合）

> [!NOTE]
> 本ドキュメントは 2026-12-06 時点の設計合意事項をまとめた設計メモであり、**実装はまだ未着手**です（コード変更・GUI 変更は行っていません）。

---

## 1. 背景と課題

### 現状の仕組みと限界
現在の Mozenz のリランキング順序は **`GruRewriter` → `ZenzaiRewriter`** です（`src/rewriter/rewriter.cc`）。

1. Zenzai が有効になる区間では、`GruRewriter` が選んだ第1候補の連結テキストが `draft_text` として `ZenzaiRewriter` に渡されます（`src/rewriter/zenzai_rewriter.cc`）。
2. `LlamaZenzaiEngine::Convert` の投機的デコード検証は **厳密な argmax 一致検証（lossless verification）** であり、`best_tok == draft_tokens[i]` でないトークンが出た瞬間にドラフトの残りを破棄して Zenzai 自身の予測トークンで上書きします（`src/zenzai/zenzai_engine.cc`）。
3. その後、`ApplyAlignedOutputToSpan` が Zenzai の出力を各文節の先頭（`index 0`）へ移動または挿入します。

その結果、GRU がオンライン学習によって第1候補を変えても、**一度 Zenzai に昇格した後のライブ変換結果（第1候補）には反映されず**、`draft_text` による投機デコードの高速化・候補一覧の 2位以下・Zenzai フォールバック時にのみ影響が限られていました。

### 狙い：差分 $\Delta_{\text{GRU}}$ だけを Zenzai に注入する
素の言語モデル性能では Zenzai (`zenz-v3.2`) が GRU より圧倒的に高いため、GRU の生スコアをそのまま Zenzai に混ぜるとベース GRU の弱さが精度を引き下げます。

しかし `GruModel` はメモリ上に以下 2 種類の重みを同時に保持しています（`src/gru_scorer/gru_model.hh`）。
- **`base_weights_buffer_`**: 学習前のベース重み
- **`weights_buffer_`**: オンライン学習後のアクティブ重み

この差を取ることで、**素の GRU の弱さを相殺しつつ、ユーザーがオンライン学習で獲得した差分（文体・表記の好み・文脈汎化）だけ** を抽出して Zenzai に加えることができます（**Proxy-Tuning**）。

---

## 2. 基本原理と役割分担

### 数式定義
任意の生成ステップ $t$ において、出力済みテキスト（＋左文脈）を $\text{ctx}$、Zenzai の候補トークン $v$ の UTF-8 文字列断片を $\text{piece}(v)$、その構成文字を $c_1, \dots, c_m$ とするとき、GRU の学習差分スコアを次式で定義します。

$$\Delta_{\text{GRU}}(\text{piece}(v) \mid \text{ctx}) = \sum_{i=1}^{m} \left(\log P_{\text{GRU,user}}(c_i \mid \text{ctx}, c_{<i}) - \log P_{\text{GRU,base}}(c_i \mid \text{ctx}, c_{<i})\right)$$

これを `SelectBestTokenLocked`（`src/zenzai/zenzai_engine.cc`）内で Zenzai ロジットおよび `PersonalNgramModel` バイアスと合算します。

$$\text{logit}'(v) = \text{logit}_{\text{Zenzai}}(v) + \text{PersonalNgram}(v) + \operatorname{clip}\!\left(\beta \cdot \Delta_{\text{GRU}}(\text{piece}(v) \mid \text{ctx}),\ -B_{\max},\ +B_{\max}\right)$$

### 設計上の合意事項

| 項目 | 決定方針 |
| :--- | :--- |
| **`PersonalNgramModel` との関係** | **両方を併用する**。<br>・`PersonalNgramModel`：読みハッシュ付きの完全一致記憶（固有名詞やインスタント速習の強いブースト）<br>・`GRU Proxy-Tuning`：文字埋め込み・隠れ状態に基づく文体・表記揺れ・類似文脈のニューラル汎化 |
| **適用フェーズ** | **ライブ変換・通常変換（Space / Focus）・文節再分割のすべてで共通適用する**。<br>モード間で結果のブレをなくし、推論キャッシュも共通利用する。 |
| **未学習時の挙動** | $\Delta_{\text{GRU}} \equiv 0$ となるため、素の Zenzai 出力と **100% 一致**（精度劣化ゼロ）。 |

---

## 3. 読み崩れ防止の3段安全ガード（常時適用）

### なぜガードが必要か（MoGRU との構造的な違い）
- **従来の MoGRU**：Mozc の辞書ラティスが「入力された読みに一致する候補のみ」を列挙し、GRU はその範囲内の順位付けのみを担当していたため、読みと無関係な候補が出ることは構造上ありえませんでした。
- **Zenzai＋Proxy-Tuning**：Zenzai は全語彙から自由生成し（単文節時は `AlignToExistingSegments` でも生成文がそのまま採用される：`src/zenzai/segment_aligner.cc`）、GRU 自体は入力の「読み（ひらがな）」を参照しません。そのため、無制限に $+\Delta_{\text{GRU}}$ を足すと、文脈的に強い別読みの語（例：`かんじ` と打ったのに `関係`）へ化けるリスクがあります。

これを防ぐため、以下の **3段ガードを常時適用** します（インスタント速習モード時の強いブーストは読みハッシュを持つ `PersonalNgramModel` に任せ、Proxy-Tuning 側のゲートは広げません）。

1. **候補ゲート（Top-$K$ ＆ ロジット差制限）**
   - `PersonalNgramModel` 適用後の Zenzai ロジットにおいて、**上位 $K = 8$ 件** かつ **1位ロジットとの差が $4.0$ 以内**（確率比でおおむね 2% 以上の、同音異義語や表記揺れ候補が入る帯域）のみを $\Delta_{\text{GRU}}$ 評価の対象とする。
2. **バイアス上限クリップ**
   - 加算するバイアス $\beta \cdot \Delta_{\text{GRU}}$ を **$[-2.5,\ +2.5]$** にクリップする。
3. **特殊トークン・不完全文字・`<unk>` の除外**
   - EOS・制御トークン（`llama_vocab_is_eog` / `llama_vocab_is_control` / Zenzai PUA `U+EE00..U+EE07` / 改行）には $\Delta_{\text{GRU}} = 0$ を強制する。
   - マルチバイト文字を途中で切る不完全な UTF-8 バイトトークンには $\Delta_{\text{GRU}} = 0$ とする（確定済み出力バイト列バッファ上で完全な UTF-8 文字が成立した時点で GRU の状態を進める）。
   - `CharIndex` で `kUnkTokenId` にフォールバックする文字については $\Delta_{\text{GRU}} = 0$ とする。

---

## 4. 計算アルゴリズムと高速化

`GruModel`（`src/gru_scorer/gru_model.hh`, `src/gru_scorer/gru_model.cc`）に以下の状態管理と共有評価 API を追加します。

1. **ゼロオーバーヘッドのスキップ判定 (`has_user_delta_`)**
   - 初期状態および `ResetToBaseWeights()` 時は `has_user_delta_ = false`。
   - 学習ステップ（`TrainOnStringWithContext` で有効学習率が正の更新）や `LoadUserWeights` / `SwapUserWeights` で有効なユーザー重みが反映されたとき `true` へ遷移。`RevertLastTrainStep` やベース同一重み復元時は状態を整合させる。
   - `has_user_delta_ == false` の間は Proxy-Tuning を呼び出さず、**推論コスト増はゼロ**。

2. **`output_only` 高速パス vs `full_bptt` 正確パス (`is_output_only_delta_`)**
   - **通常（既定の `online_learning_mode = "output_only"` およびインスタントモード）**：
     埋め込み層・GRU セル重みはベースと完全一致し、出力層 (`w_out_`, `b_out_`) のみ変化しているため、`user` と `base` の隠れ状態 $h$ は同一。**隠れ状態 1 本だけ** を追跡すればよく、計算量が半分で済む。
   - **`online_learning_mode = "full"` / `"full_bptt"` の場合**：
     `base` と `user` でセル重みも異なるため、**`user_h` と `base_h` の 2 本を並行追跡** して厳密な $\Delta_{\text{GRU}}$ を算出する。

3. **ステップあたり 1 回の共有対数確率計算**
   - 各トークン選択ステップで、現在の隠れ状態から `user` と `base` の全語彙 `log_probs` ベクトルを **1 回ずつ** 計算しておく。
   - ゲートを通過した高々 $K$ 個のトークンについては、1 文字目の $\Delta$ をベクトルの O(1) ルックアップで取得し、2 文字目以降があるトークンだけ一時的な隠れ状態（$h_{\text{tmp}}$）をコピーして残文字分のステップを進める。
   - 計算量は 1 トークンあたり数〜数十マイクロ秒規模を見込む。

---

## 5. アーキテクチャ・投機的デコード・キャッシュ整合性

### モジュール依存関係（循環依存の回避）
`src/zenzai/` が `src/gru_scorer/` や `src/rewriter/` に直接依存して循環依存・ビルド肥大化を起こさないよう、抽象インターフェースを新設します。

```
GruRewriter ──(実装提供)──▶ GruProxyScorer / GruProxySession (src/zenzai/gru_proxy_scorer.h)
                                         ▲
                                         │ (ZenzaiRequest 経由でオプショナル受け取り)
ZenzaiRewriter ──────────────▶ LlamaZenzaiEngine (src/zenzai/zenzai_engine.{h,cc})
```

- `GruProxyScorer` はセッション生成（左文脈で初期化）および設定・エポック参照の最小インターフェースとする。
- スレッド安全性：Zenzai 推論中に `GruRewriter::Finish` 等が `model_` を書き換えないよう、セッションは必要な重みスナップショットを安全に参照（またはロック方針を明確化）し、推論スレッドと学習スレッドの競合を防ぐ。

### 投機的デコード検証ループとの整合
- `LlamaZenzaiEngine::Convert` の投機検証ループ（`src/zenzai/zenzai_engine.cc`）でも、`prompt.left_context` で初期化した `GruProxySession` を 1 トークン分ずつ進めながら `SelectBestTokenLocked` を呼ぶ。
- ドラフトとミスマッチした地点では、その時点で採用された `best_tok` で状態を 1 歩進めて後続の自己回帰デコードループへそのまま引き継ぐ。
- これにより、**投機検証パスと通常自己回帰パスの生成結果は 100% 一致** し、かつ GRU が学習した文体に Zenzai 側も寄ることで **投機デコードのヒット率向上** にも寄与する。

### LRU キャッシュの自動無効化
- `GruRewriter` に単調増加の `weights_epoch_` を導入し、`TrainOnStringWithContext` / `LoadUserWeights` / `SwapUserWeights` / `RevertLastTrainStep` / `ResetToBaseWeights` / プロファイル切替の各タイミングでインクリメントする。
- `ZenzaiRewriter` の `CacheEntry` およびキャッシュ参照・格納（`LookupCacheLocked` / `StoreCacheLocked`）に、`ngram_epoch` に加えて **`gru_weights_epoch`** と Proxy-Tuning 設定のハッシュ／比較（ON/OFF・$\beta$・$K$・ゲート幅・クリップ上限）を含め、確定学習や Revert 直後に古いキャッシュが返るのを防ぐ。

---

## 6. 設定パラメータ（`mozenz_config.ini` のみ・GUI 変更なし）

CI のビルド時間制限に配慮し、当面 **Qt 設定画面 GUI（`config_dialog`）には手を加えず**、`GruPenaltyConfig`（`src/config/gru_config.h`）および `GruConfigManager`（`src/config/gru_config.cc`）のみにプロファイル別設定（継承・INI 読み書き・ホットリロード対応）として追加します。

| INI キー名 | 型 | 既定値 | 説明 |
| :--- | :--- | :--- | :--- |
| `enable_zenzai_gru_proxy` | `bool` | `true` | GRU Proxy-Tuning の有効 / 無効 |
| `zenzai_gru_proxy_scale` | `double` | `1.0` | $\Delta_{\text{GRU}}$ に掛ける重み係数 $\beta$ |
| `zenzai_gru_proxy_top_k` | `int32_t` | `8` | 評価対象とする Zenzai 上位トークン数 $K$ |
| `zenzai_gru_proxy_max_logit_gap` | `double` | `4.0` | 1位とのロジット差の上限（読み崩れ防止ゲート） |
| `zenzai_gru_proxy_max_bias` | `double` | `2.5` | 1トークンあたりのバイアス加算幅クリップ上限 $B_{\max}$ |

※既存パラメータ（`gru_score_weight` や `alpha` 等）は Mozc Viterbi コストとの合算単位であり、Zenzai のロジット（対数尤度スケール）とはスケールが異なるため独立させています。

---

## 7. スコア表示（`show_gru_score` ON 時の可視化）

実用中に Proxy-Tuning の動作や効き方を候補一覧上で確認できるよう、`show_gru_score` が有効な場合に Zenzai＋Proxy-Tuning の詳細スコアを表示します。

1. **`ZenzaiResult` への診断メタデータ追加**（`src/zenzai/zenzai_engine.h`）
   - `proxy_active`: Proxy-Tuning が有効かつユーザー学習差分で稼働したか
   - `proxy_flipped_tokens`: $\Delta_{\text{GRU}}$ によって Zenzai の第1位トークンが逆転したトークン数
   - `proxy_applied_delta_sum`: 実際に選ばれたトークン列に適用されたクリップ後バイアスの合計
   - `proxy_max_abs_delta`: デコード中に適用された最大バイアス絶対値
   - `proxy_scale`: 使用した係数 $\beta$

2. **候補 `description` への出力フォーマット**（`ZenzaiRewriter` の `ApplyAlignedOutputToSpan` 周辺）
   - 既存の `GRU:...` タグは消さずに保持し、Zenzai スコアタグ（`ZENZ:...`）を追記（既存があれば置換）する。
   - **通常（Proxy-Tuning 非稼働 / 差分なし）**：
     `GRU:-2.31[E:4120][α:800] ZENZ:-0.42`
   - **Proxy-Tuning 稼働・逆転あり**：
     `GRU:-2.31[E:4120][α:800] ZENZ:-0.42[PΔ:+1.85/2flip/β:1.0]`
   - **Proxy-Tuning 稼働・逆転なし**：
     `GRU:-2.31[E:4120][α:800] ZENZ:-0.42[PΔ:+0.40/0flip/β:1.0]`

---

## 8. 変更対象ファイル一覧とテスト計画

### 主な変更対象ファイル
1. `src/gru_scorer/gru_model.hh`, `src/gru_scorer/gru_model.cc`
   - `has_user_delta_` / `is_output_only_delta_` 状態追跡、ベース・ユーザー間の共有 `log_probs` および $\Delta_{\text{GRU}}$ 評価メソッド追加
2. `src/zenzai/gru_proxy_scorer.h`（新規）, `src/zenzai/BUILD.bazel`
   - `GruProxyScorer` / `GruProxySession` / `GruProxyConfig` 抽象定義
3. `src/zenzai/zenzai_engine.h`, `src/zenzai/zenzai_engine.cc`
   - `ZenzaiRequest` へのプロキシ設定追加、`SelectBestTokenLocked` への 3段ガード付き $\Delta_{\text{GRU}}$ 融合、投機検証ループと自己回帰ループ双方でのセッション同期、`ZenzaiResult` 診断フィールド記録
4. `src/config/gru_config.h`, `src/config/gru_config.cc`
   - 5個の設定キーの追加、パーサ／シリアライザ／プロファイル継承対応
5. `src/rewriter/gru_rewriter.h`, `src/rewriter/gru_rewriter.cc`
   - `weights_epoch_` 管理とスレッドセーフな `GruProxyScorer` 実装・提供
6. `src/rewriter/zenzai_rewriter.h`, `src/rewriter/zenzai_rewriter.cc`
   - `GruProxyScorer` 接続、キャッシュキーへの `gru_weights_epoch` / 設定反映、`show_gru_score` 時の `ZENZ:...` スコア表示更新

### ローカル単体テスト計画（`bazel test`）
CI ビルドではなくローカルの `bazel test` で以下を網羅検証する計画です。

- **`src/gru_scorer/gru_scorer_test.cc`**
  - 未学習時および `ResetToBaseWeights()` 後に `has_user_delta() == false` かつ $\Delta_{\text{GRU}} == 0$ となること
  - `TrainMode::kOutputOnly` と `TrainMode::kFullBptt` の双方で学習後に学習語句の $\Delta_{\text{GRU}} > 0$ となること
  - `RevertLastTrainStep()` で重み・差分フラグとも正確に元へ戻ること
- **`src/config/gru_config_test.cc`**
  - `enable_zenzai_gru_proxy` 等 5 キーのパース・書き出し・プロファイル別上書き継承
- **`src/rewriter/zenzai_rewriter_test.cc`（およびエンジン単体テスト）**
  - 未学習時は Proxy-Tuning ON でも Zenzai 出力が完全に不変であること
  - 学習後はロジット差 $\le 4.0$ の同音異義語トークンが $\Delta_{\text{GRU}}$ によって逆転し、`proxy_flipped_tokens > 0` が返ること
  - ロジット差 $> 4.0$ の別読みトークン・EOS・制御文字・不完全 UTF-8 トークンにはバイアスが乗らず、クリップ上限 $B_{\max}$ も厳守されること
  - `draft_text` 有無（投機的デコード経路 vs 通常自己回帰デコード経路）で生成結果が完全一致すること
  - `Finish` での学習および `Revert` 実行により LRU キャッシュが即座に無効化され、最新重みが結果に反映されること
  - `show_gru_score` ON 時に候補の `description` へ `ZENZ:...` および `[PΔ:...]` が付与されること
