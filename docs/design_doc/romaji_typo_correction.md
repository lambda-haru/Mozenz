# ローマ字打鍵ミス検知・修正機能 設計仕様書

> [!NOTE]
> 本ドキュメントは 2026-12-18 時点の設計合意事項（計算量・確率モデル精査後の改訂版）をまとめた仕様書であり、**実装はまだ未着手**です（コード変更・GUI 変更は行っていません）。

---

## 1. 背景と目的

Mozenz ではすでに Zenzai (`zenz-v3.2`)・文字単位 GRU Scorer・Mozc 辞書/Viterbi のハイブリッド変換により、**「入力された読み（ひらがな）が正しい場合」の文脈変換・同音異義語選択・文節再分割** は高い精度で機能します。

一方、日本語ローマ字入力時に物理的な打鍵ミスが起きると読み自体が壊れるため、後段の変換エンジンがどれだけ高精度でも救済できない課題が残っています。既存の関連機構は以下の通り限定的です。

- **`KeyCorrector`**（`src/converter/key_corrector.cc`）: ひらがな変換後の文字列に対してごく一部の固定ルール（「んあ→んな」「にゃ→んや」「mば→んば」「っっ→っ」「きゅ[^う]→きゅう」）を扱うのみで、**生ローマ字キー列やキーボード配列距離を一切参照しない**。
- **`CorrectionRewriter`**（`src/rewriter/correction_rewriter.cc`）: 「ふいんき→雰囲気」「すくつ→巣窟」等の静的読み誤り辞書のみ。
- **`EnglishFallbackRewriter`**（`src/rewriter/english_fallback_rewriter.cc`）: 未確定ローマ字や高コスト文節を検出して英単語候補を復元するが、日本語の打ち間違いには対応しない。
- **`LanguageAwareRewriter`**（`src/rewriter/language_aware_rewriter.cc`）: 英語入力のローマ字生テキスト提示用。

本機能は、`ComposerData` が保持する**生ローマ字列（`GetChunkSpans()`）**と、Mozenz 既存の **ローマ字テーブル・Mozc 辞書/Viterbi・GRU Scorer・Zenzai エンジン・`LiveAlert` 基盤** を組み合わせ、追加モデルファイルを増やさずにローマ字打鍵ミスの検知・修正・安全な学習保護を実現することを目的とします。

---

## 2. 対象スコープと非対象

### 2.1 対象とする打鍵ミス（v1 主軸：ローマ字打鍵ミス 1〜5）

| 分類 | 具体的な現象 | 典型例 |
| :--- | :--- | :--- |
| **1. 未確定子音残存・母音抜け** | ひらがな列中に変換不能な半角アルファベットが残る | `tesuto` → `testo`（`てsと`）<br>`pasokon` → `pasokonn` / `ぱそこn` |
| **2. 隣接キー置換（Substitution）** | QWERTY 配列上の近接キーを誤打し、未確定文字残存または別のひらがなに化ける | `henkan` → `hwnkan`（`e`→`w`）<br>`nihon` → `nihin`（`にひん`）<br>`sakura` → `dakura`（`だくら`） |
| **3. 打鍵順の逆転（Transposition）** | 左右手や子音・母音のタイミングズレによる隣接2文字の入れ替わり | `koto` → `ktoo`（`くとお`）<br>`desu` → `dseu`（`dせう`）<br>`shimasu` → `hsimasu` / `shimaus` |
| **4. 脱落・文字抜け（Deletion）** | 母音・子音・拗音（`y`）・促音（`っ`）・撥音（`ん`）・長音の抜け | `kyou` → `kou`（`こう`）<br>`zasshi` → `zashi`（`ざし`）<br>`toukyou` → `tokyo`（`ときょ`） |
| **5. 挿入・二重押し・かすり（Insertion）** | キー長押し/バウンスによる連打、または隣接キーの同時かすり押し | `arigato` → `aarigato`（`あありがと`）<br>`zasshi` → `zassshi`（`っsし`）<br>`henkan` → `hrenkan` |

※ 補助対応として、先頭 1 文字のみ Shift が残るケース（例: `Henkan` の `H` → `h` 正規化）は低コストの正規化候補として許容します（ただし文中の意図的な大文字混在や英字識別子には抑制ガードを適用）。

### 2.2 v1 の対象外（スコープ外）

- **英単語自体のスペルミス補正**（例: `mregesuru` → `mergeする`）
- **英数モードでの日本語ローマ字打ち忘れ**（例: 直接入力モードで `neko` を打った場合）
- **JIS かな配列入力時の隣接キー誤打**（`preedit_method() == config::Config::KANA` 時は動作しない）
- **読み誤り・同音異義語誤用の静的辞書拡張**（`CorrectionRewriter` 領域）
- **ユーザー個人のタイポ癖の永続学習**（v2 以降の拡張課題として分離）

---

## 3. UX・動作方針（ハイブリッド型）

### 3.1 通常変換（Space 変換）

- **修正候補の提示**: 検知・検証を通過した修正候補を通常候補と並べて提示します。
  - **構造破綻（未確定 ASCII 残存や極端な高 Viterbi コスト）** かつ高い改善が見込める場合：修正候補を第 1 候補（Top-1）に昇格させ、元の入力（そのままの読み／カタカナ等）も第 2 候補以降に必ず残します。
  - **文脈異常検知（有効なひらがなに化けている場合）**: 十分な改善幅を満たす場合のみ上位提示（確信度に応じて Top-1 または Top-2）し、誤検知時のユーザー選択負荷を最小化します。
- **候補メタデータ・ラベル表示**:
  - 修正候補には `converter::Attribute::TYPING_CORRECTION`（`src/converter/attribute.h`）を付与します。
  - `description` に補正元の読みと修正後の読みが分かるラベル（例: `補正: へんかん`、および `show_gru_score` 有効時はスコア内訳を併記）を表示します。
  - 元の入力候補を誤って押し隠さないため、**確定前の Space 候補選択でいつでも元入力に戻せる**設計とします。

### 3.2 ライブ変換（リアルタイム自動変換）

ライブ変換は入力中に自動的に変換表示が切り替わるため、誤補正の違和感を抑えつつキー入力の応答性を死守する目的で**2 段階の厳格な安全・速度ポリシー**を採ります。

1. **高確信度自動補正（Auto-Fix）**:
   - 毎打鍵では **Stage 1（構造破綻）＋ 残り予算内で明確な異常がある時のみ GRU ベースの Stage 2** を実行し、**追加の Zenzai 推論は一切呼びません**（`typo_live_budget_ms = 5 ms` 厳守）。
   - 改善スコア差 $\Delta \ge \theta_{\text{auto}}$ かつ編集コスト上限以下であり、プロファイル別ガード（例: `coding` では英字列の誤補正を抑止）を通過した場合に限り、ライブ変換のプレエディットへ自動適用します。
   - **前提**: ライブ変換中の自動補正は、**「読み自体は保持している `Composer` の生入力」を破壊しません**。したがって `Backspace` や通常変換（`Space`）への移行時には元の生入力・元の読みへ復元でき、いつでも元の解釈に戻せます。
2. **曖昧帯（Alert / 元入力維持）**:
   - $\theta_{\text{alert}} \le \Delta < \theta_{\text{auto}}$ の場合、ライブ変換中のテキストは**自動書き換えせず元の入力（または通常変換結果）を維持**します。
   - 前文節固定＋段階的自動確定（`enable_live_conversion_auto_commit`）が有効な場合、Auto-Commit 直前の `ReviewLiveAutoCommit` にて当該スパンをフラグし、既存の **LiveAlert 機構** で通知して自動確定を一時保留します（このタイミングのみ Zenzai 検証パスへ相乗り可能）。
   - `enable_live_conversion_auto_commit` が無効な場合は、ユーザーが `Space` を押したタイミングで通常変換候補として修正案を選択できます。

### 3.3 既存 `LiveAlert` 拡張仕様（Phase 3）

現在 `Segments::LiveAlertSpanDiff`（`src/converter/segments.h`）および `commands::Preedit::LiveAlertDiff`（`src/protocol/commands.proto`）は `reading`・`zenzai_value`・`gru_value` を持つ設計になっています。これをタイポ疑い警告にも対応できるよう拡張します。

- `LiveAlertDiff` に警告種別（例: `AlertKind`：`ENGINE_DISAGREEMENT` / `TYPO_SUSPECTED`）および修正案の読み・表記（例: `suggested_reading`, `suggested_value`）を保持できるフィールドを追加します（後方互換を維持し、`ENGINE_DISAGREEMENT` の既存挙動を壊さない）。
- Win32（`src/renderer/win32/live_alert_window.{h,cc}`）・macOS（`src/renderer/mac/LiveAlertWindow.{h,mm}`, `MoGRUAlertView.swift`）・Linux GNOME 拡張（`src/unix/gnome_extension/preedit_overlay_helper.js`）で「タイプミス候補: `にひんご` → `日本語 (にほんご)`」のように視認できる非フォーカス警告カードを表示し、誤ったままの Auto-Commit を防止します。

---

## 4. 2段階異常検知と誤検知抑制

計算コストと誤検知（固有名詞・ネットスラング・専門用語・造語の勝手な書き換え）を抑えるため、**常時探索は行わず**、以下の 2 段階で異常スパンを検知した時だけ局所探索を起動します。

### 4.1 Stage 1：構造破綻トリガー（低コスト・高精度）

以下のいずれかを満たす変換文節（または連続する未解決スパン）を対象にします。

1. **未確定ローマ字・ASCII 残存**:
   - 文節の読み（`segment.key()`）に `a-z` / `A-Z` / 全角英字が混在している（例: `てsと`, `hｗんかん`, `dせう`）。
   - ただし、先述の英語フォールバック・プロファイル別英字ガードに該当するものは除外・優先度調整します。
2. **Viterbi 異常高コスト**:
   - 先頭候補の `wcost`（または隣接文節を含む文脈 `cost`）が所定の閾値（例: `typo_trigger_viterbi_cost`、Phase 1 実測キャリブレーション後の既定値 `7500`）を超過している。
   - 1 文字が `UNKNOWN` 品詞や 1 文字細切れ連続（例: `く/と/お` のような不自然な単漢字・ひらがな細切れ）になっている場合も含みます。

### 4.2 Stage 2：文脈異常トリガー（有効ひらがな化け救済）

Stage 1 をすり抜ける「ひらがな列としては合法だが文脈的におかしい」ケース（例: `にほんご` → `にひんご`、`かんけい` → `かんくり`、`きょう` → `こう`）を拾うため、`GruRewriter` / `ZenzaiRewriter` のスコア評価結果を利用します。

1. **GRU 文脈スコア異常**:
   - 対象スパンの 1 文字あたり GRU 対数確率が閾値（例: `typo_context_trigger_log_prob_per_char`）を下回る、または最良候補と次点の確信度マージンが低く全体尤度が著しく低い場合。
   - **ライブ変換の毎打鍵時**: `typo_live_budget_ms` の残り予算に余裕があり、かつ GRU スコア低下が明確なスパン（例: より厳しいライブ専用閾値未満）に限定して発火させます。
2. **Zenzai 文脈スコア異常（通常変換・Zenzai ルート時）**:
   - `ZenzaiRewriter` で既存の生成フォールバック発火条件と同等水準の「文脈適合度低下」（`best_zenzai_lp / chars <= threshold` 等）が発生したスパンで探索を起動します。
   - **役割分担とコスト抑制**: 異なる読み候補の比較そのものは **Viterbi ＋ GRU（`ScoreStringWithContext`）** で完結させ、Zenzai は「選ばれた最有望修正読み Top-1 の漢字表記仕上げ」にのみ最大 1 回呼び出します（第 5.4 節参照）。

### 4.3 誤検知（False Positive）抑制ガード

- **対象除外パターン**:
  - URL・メールアドレス・ファイルパスらしき文字列（`.` `/` `@` `:` `_` 等を含む連続英数字列）。
  - 純粋な数値列・記号列・先頭から末尾まで全文字が意図的な英字大文字略語（`API`, `CPU` 等）。
  - 確定済みユーザー辞書登録語（`Attribute::USER_DICTIONARY`）に完全一致しているスパン。
  - 短すぎる読み（ローマ字長 2 文字以下、またはひらがな 1 文字相当）は探索対象外とする。
- **プロファイル別感度制御**:
  - `coding` プロファイルではプログラミング識別子・コマンド名の誤補正を防ぐため、Stage 2 をデフォルト抑制（または厳しい閾値）とし、明らかな未確定子音混入でも英単語/識別子らしさを優先確認します。
- **セッション内拒否語抑止**:
  - 一度ユーザーが修正候補を拒否したパターンは同一セッション内で自動再発火しません（詳細は第 7 節）。

---

## 5. アルゴリズム設計

```mermaid
flowchart TD
    A["異常検知トリガー (Stage 1: 構造破綻 / Stage 2: 残予算内GRUまたはZenzaiスコア低下)"] --> B["局所ウィンドウ特定 (問題文節 ± 前後文節と対応 ChunkSpan)"]
    B --> C{"EnglishFallback 完全一致チェック"}
    C -->|"登録英単語に完全一致"| D["英語候補を優先しつつ GRU 文脈スコア共存評価へ"]
    C -->|"不一致 / 部分破綻"| E["Stage A: Trie 誘導型ビーム生成 (Table 逐次枝刈り・編集距離 1〜2)"]
    E -->|"未確定文字残存 / 枝刈り"| G["即時破棄"]
    E -->|"有効なひらがな列"| F["Stage B1: DictionaryInterface 事前フィルタ (HasKey / LookupPrefix)"]
    F -->|"辞書非該当"| G
    F -->|"有望読みのみ残存"| H["Stage B2: 予算付き局所 ImmutableConverter (ライブ 4〜6読み / Space 8〜10読み)"]
    H --> I["Stage C1: 読み選択 (Viterbi + 無条件 GRU P(v|ctx) + EditCost)"]
    I --> J{"改善スコア Δ と閾値判定"}
    J -->|"通常変換: Δ >= θ_suggest"| K["Stage C2: Zenzai 仕上げ (有効時 Top-1 修正読みのみ 1 回) → TYPING_CORRECTION 挿入"]
    J -->|"ライブ変換: Δ >= θ_auto"| L["高確信度 Auto-Fix 適用 (追加 Zenzai なし)"]
    J -->|"ライブ変換: θ_alert <= Δ < θ_auto"| M["元入力維持 + Auto-Commit 前に LiveAlert 保留"]
    J -->|"Δ < θ_suggest / θ_alert"| N["補正なし (元変換を維持)"]
```

### 5.1 局所探索ウィンドウと `ChunkSpan` 対応付け

- `ComposerData::GetChunkSpans()`（`src/composer/composer.h`）から、各文字チャンクの `preedit_start`, `preedit_len`, `raw_start`, `raw_len`, `raw`, `is_romaji` を取得します。
- 異常が検知された文節範囲 `[seg_start, seg_end)` に対応する `preedit` オフセット（ライブ変換の Prefix Freezing 中は `request.options().base_preedit_offset` を加算）から、生ローマ字列 `raw_slice` を切り出します。
- **文脈引き込みの最適化**:
  - タイポが文節境界を壊している場合（例: `watashi` → `watadgi` が `わ/ただ/ぎ` の複数文節に割れる、あるいは前後の助詞・子音と癒着する）に対応するため、**異常文節単独だけでなく前後 1 文節までを連結した局所ウィンドウ（最大長例: ひらがな 16 文字 / 生ローマ字 32 文字上限）** を探索単位とします。
  - 残りの正常な前方・後方文節は固定し、`left_context` / `right_context` としてのみ評価に渡すことで長文入力時でも計算量を $O(1)$ に抑えます。

### 5.2 QWERTY 2D 物理距離モデルとローマ字編集候補生成

キーボード上のキー $(x, y)$ 座標（標準 QWERTY 配列の行オフセット込み、例: Q=(0,0), W=(1,0), A=(0.25,1), S=(1.25,1), Z=(0.75,2) 等）に基づき、ユークリッド距離 $d(k_1, k_2)$ を計算して編集コストを定義します。

1. **置換（Substitution）**:
   - 隣接キー（$d \le d_{\text{adj}}$、主に上下左右・斜め 4〜6 キー近傍）のみ許可し、低コスト $c_{\text{sub}} = c_0 + \alpha \cdot d(k_1, k_2)$ を設定。遠距離キー置換は生成しない（または Stage 1 の未確定子音箇所に限定）ことで分岐数を抑制。
2. **転置（Transposition）**:
   - 隣接する 2 文字 $s[i], s[i+1]$ の入れ替え（`ktoo`→`koto`, `dseu`→`desu`）。編集距離 1 相当の低コスト $c_{\text{trans}}$ を割り当てます。
3. **脱落補完（Deletion / Insertion into broken string）**:
   - **組み合わせ爆発の抑止（ドメイン制約）**: 任意位置への全子音総当たり挿入は行わず、以下に限定します。
     - 未確定子音位置への母音 `{a, i, u, e, o}` および拗音 `y` 補完（`てsと` → `tesuto`）
     - `n`（撥音）・促音（後続子音重ね）・母音長音化（`o`→`ou` 等）の補完
4. **余分キー削除（Insertion removal）**:
   - 連続同一文字の縮約（`aaa`→`aa`/`a`, `ttt`→`tt`, `nnn`→`nn`/`n`）を低コスト化。
   - 隣接キーとの二重押し（`s[i]` と `s[i+1]` のキー距離が近い場合、どちらか片方の削除）を低コスト化。
5. **大文字先頭正規化（補助）**:
   - ローマ字チャンク先頭 1 文字のみが大文字（例: `Henkan`）の場合、`h` への小文字正規化を極小コストで生成。

**探索制約（計算量保証）**:
- ローマ字テーブル（`composer::Table`）を先頭から逐次参照しながら進める **Trie 誘導型ビーム探索** により、途中で有効なかな連鎖にならない枝をその場で切り捨てます。
- 最大編集距離 $E_{\max} = 2$（ライブ変換中は原則 $E_{\max} = 1$、または未確定子音救済のみ 2）、中間ビーム幅の上限（`max_romaji_beam = 64`）を設けます。
- なお、`っ`（`xtu` / `ltu` / 子音重ね）や `ん`（`n` / `nn` / `n'`）など同一かなを表す複数のローマ字表現による重複を防ぐため、ひらがな変換後の文字列をキーに重複排除（最小編集コストのみ保持）を行います。

### 5.3 多段高速枝刈り（Table → DictionaryInterface → 予算付き Viterbi）

1. **Stage A（`composer::Table` ローマ字完全変換フィルタ）**:
   - `ComposerData` からローマ字 `Table` を参照できるようにし（必要最小限の公開アクセサ追加）、Trie 誘導ビーム展開で生成された候補が `Table::LookUpPrefix` 等で末尾まで完全に有効なひらがな列になるかを検証します（末尾 `n` 確定ルール等も `CharChunk` / `Composition` と整合）。
   - **ASCII 文字や未確定子音が残った候補は即座に破棄**します。先頭/末尾のみ正常なスパンでは実際に変化した最小範囲のみを抽出します。

2. **Stage B1（`DictionaryInterface` 事前フィルタ）**:
   - Stage A を通過したひらがな候補列に対し、重いラティス構築の前に `DictionaryInterface`（`src/dictionary/dictionary_interface.h`）の `HasKey` / `LookupPrefix` で辞書存在性を軽量チェックします。
   - 先頭部分から有効な自立語・付属語が一切引き出せない無意味なひらがな列をここで除外し、`ImmutableConverter` の呼び出し回数を削減します。

3. **Stage B2（予算付き局所 `ImmutableConverter::Convert`）**:
   - Stage B1 を通過した読みのうち、編集コスト上位の読み（**ライブ変換時は最大 4〜6 読み、Space 変換時は最大 8〜10 読み**）のみに限定して局所 `ImmutableConverter::Convert`（`max_conversion_candidates_size = 4〜8`）を実行します。
   - 各イテレーション前に経過時間をチェックし、ライブ変換時は `typo_live_budget_ms`（既定 `5 ms`）に到達した時点で以降の探索を安全に打ち切ります。

### 5.4 読み選択と Zenzai 表記仕上げの分離（Stage C）

> [!IMPORTANT]
> **なぜ Zenzai の `ScoreCandidates` で異なる読み候補同士を比較しないのか**
> Zenzai（`zenz-v3.2`）は $\log P(v \mid \text{reading}, \text{ctx})$ という**読みに条件付けた変換確率**を出力します。そのため、壊れた読み（例: `ニヒンゴ`）をそのままプロンプトに入れても、音訳として `"にひんご"` に対して高い条件付き確率を出してしまい、「`にひんご` より `日本語` の方が文脈として自然」という異読み間の勝敗を直接測る用途には適しません。一方、文字単位 GRU（`GruModel::ScoreStringWithContext`）は**読みに依存しない純粋な言語モデル $\log P_{\text{GRU}}(v \mid \text{ctx})$** を計算できるため、異なる読みの変換結果同士を公平かつ高速（1〜2 ms）に比較できます。

1. **Stage C1：読み選択（Viterbi ＋ GRU ＋ 編集コストで完結）**:
   - Stage B2 を通過した各修正読み $r$ の上位表記候補 $v$ と、元入力の最良候補 $(r_0, v_0)$ を以下の統一スコアで評価します。
     $$\text{Score}_{\text{read}}(r, v) = \lambda_{\text{GRU}} \cdot \log P_{\text{GRU}}(v \mid \text{ctx}) - \lambda_{\text{edit}} \cdot \text{EditCost}(r_{\text{raw}} \to r) - \text{Cost}_{\text{vit}}(r, v)$$
   - 改善幅 $\Delta = \text{Score}_{\text{read}}(r^*, v^*) - \text{Score}_{\text{read}}(r_0, v_0)$ に基づき、3 つの閾値で挙動を決定します。
     - **通常変換候補提示**: $\Delta \ge \theta_{\text{suggest}}$
     - **ライブ変換 Auto-Alert**: $\theta_{\text{alert}} \le \Delta < \theta_{\text{auto}}$
     - **ライブ変換 Auto-Fix**: $\Delta \ge \theta_{\text{auto}}$ かつ編集距離 $\le 1$（または未確定文字解消で $\text{EditCost}$ が上限以下）

2. **Stage C2：Zenzai による表記仕上げ（通常変換 Space 時のみ・最大 1 回）**:
   - 通常変換で修正読み $r^*$ が $\Delta \ge \theta_{\text{suggest}}$ を満たして採択され、かつエンジンモードが `zenzai` または `auto`（Zenzai 利用可能）である場合のみ、**選ばれた Top-1 修正読み $r^*$ 1 本に対してのみ** `ZenzaiRewriter` の変換・リランキングを **1 回だけ** 実行し、その読みにおける最良の漢字表記（同音異義語選択）を確定します。
   - `BuildZenzaiPrompt` は先頭に文脈・プロファイル、末尾に `\uEE00<読み>\uEE01` を置くため、既存の `LlamaZenzaiEngine` の `cached_tokens_` 最長共通接頭辞（LCP）KV キャッシュ再利用がそのまま効き、重い文脈プレフィルをやり直さずに末尾数〜十数トークンのみの低コストで仕上げられます。
   - ライブ変換の毎打鍵時は Stage C2 を行わず、Stage C1 の結果のみで即座に応答します（`ReviewLiveAutoCommit` 実行時のみ既存の 1 パス内で検証）。

---

## 6. パイプライン統合・英語フォールバック・プロファイル連携

### 6.1 `Rewriter` パイプライン上の位置と協調

現在の [rewriter.cc](file:///home/haruhiro/repos/C++/Mozenz/src/rewriter/rewriter.cc#L176-L205) の順序は以下の通りです。

```text
EnglishFallbackRewriter
  → UserBoundaryHistoryRewriter
    → GruRewriter
      → ZenzaiRewriter
```

タイポ補正はこの流れに自然に統合するため、以下のように設計します。

1. **共通コアモジュール `TypoCorrector`**（例: `src/rewriter/typo_corrector.{h,cc}` または `src/typo/`）を新設し、状態を持たない純粋な探索・枝刈りエンジン＋セッション抑止ストアと分離します。
2. **Stage 1（構造破綻）と英語フォールバックの協調**:
   - `EnglishFallbackRewriter` は `Rewrite()` および `CheckResizeSegmentsRequest()` において、生ローマ字列が登録英単語（基本辞書 + ユーザー追加英単語）に一致するかを検査します。
   - **登録済み英単語への完全一致が成立したスパン**では、`EnglishFallbackRewriter` が最優先で英語候補を出力します。
   - タイポ補正側（`TypoCorrector` / `TypoRewriter`）は、英語候補が残る場合でも日本語タイポ候補を共存させ、後続の `GruRewriter` / `ZenzaiRewriter` に文脈評価を委ねます。ただし、**英語辞書完全一致の候補には一定の優先マージン**を持たせ、たとえば `coding` プロファイルで `merge` と打ったのに日本語へ誤補正される事態を防ぎます。
3. **Stage 2 と Zenzai 仕上げの協調**:
   - `GruRewriter` は通常の GRU 評価・リランキングを行った結果、Stage 1（構造破綻）または Stage 2（GRU スコア異常）に該当するスパンで `TypoCorrector` を実行し、読み選択（Stage C1）を完了して修正候補を出力・記録します。
   - 後続の `ZenzaiRewriter` は、通常変換（Space）時に修正候補が採択されている（または Zenzai 自身の低スコア判定で Stage 2 が発火した）場合、選ばれた Top-1 修正読み 1 本だけを対象に表記仕上げ（Stage C2）を 1 回行います。
   - **Zenzai 未ロード時や `gru` モード、およびライブ変換毎打鍵**: `GruRewriter` 側で完結して動作し、Zenzai の追加コストはゼロです。

### 6.2 文節境界が異なる修正候補の表現

`hwnkan`（1文節に収まる）と異なり、`watadgi`（`わ/ただ/ぎ` の 3 文節に分かれている）を `わたし`（1 文節）に直すなど、**元スパンと文節数が変わるケース**があります。

- Mozc の `Candidate::converted_segment_count`（`src/converter/candidate.h#L97`）および `Segment` 結合機構（`EnglishFallbackRewriter` が複数文節に跨がる候補を先頭文節に統合・あるいは `converted_segment_count` で扱う実装）にならい、以下のどちらかで統一的に扱います。
  - **単一文節または全スパン統合型**: 修正後の読みが 1 文節（または連続 1 候補 `inner_segment_boundary` 付き）になる場合、`converted_segment_count = span_len` を設定するか、構造破綻スパンでは文節統合を行い元の複数文節列も下位候補/メタ情報として復元可能にする。
  - **ライブ変換 Auto-Fix 時**: `Segments` の該当スパンを修正後の文節列（`Segment` の鍵は元読み or 補正読み、詳細は第 7 節参照）に差し替え、`Resize` が不要な形で直接反映します。

### 6.3 レイテンシ予算・計算量サマリー・キャッシュ

| 実行状態 | 実行する処理パス | 想定追加コスト | タイムアウト／上限ガード |
| :--- | :--- | :--- | :--- |
| **正常打鍵（未発火）** | ASCII 混在チェック＋`wcost`/スコア閾値比較のみ | **実質 0 ms**（μs 未満） | ― |
| **ライブ変換発火（毎打鍵）** | Trie 誘導ビーム → `DictionaryInterface` → 局所 `ImmutableConverter`（最大 4〜6 読み）→ GRU 比較（**Zenzai 追加呼び出しなし**） | **1〜5 ms 以内** | `typo_live_budget_ms = 5 ms` 経過で即打切り |
| **通常変換発火（`gru` モード）** | 同上（最大 8〜10 読み）→ GRU 比較 | **数 ms** | 読み上限・ビーム幅上限 |
| **通常変換発火（`auto` / `zenzai`）** | 上記（読み選択）＋ Top-1 修正読み 1 本のみ Zenzai 仕上げ（LCP KV 再利用で末尾のみ評価） | **数 ms 〜 数十 ms** | 既存 `zenzai_conversion_timeout_ms = 500 ms`（タイムアウト時は GRU 結果へフォールバック） |

- **キャッシュ**: `(raw_romaji_slice, left_char_context, profile, suppression_epoch)` をキーとする小型 LRU キャッシュを保持し、ライブ変換で末尾に 1 文字打ち足すたびの重複計算や、Space 変換移行時の再計算を高速化します。

---

## 7. オンライン学習汚染防止 & 誤補正抑止（v1）

第 1 節・コード調査で確認した通り、現在の各 `Rewriter::Finish()` は以下のように読み（`key`）を参照します。

- `UserSegmentHistoryRewriter::Finish`（`src/rewriter/user_segment_history_rewriter.cc`）: `Attribute::NO_HISTORY_LEARNING` が無ければ `segment.key()` と `candidate.content_key` を `segment_<profile>.db` に記録。
- `UserBoundaryHistoryRewriter::Finish`（`src/rewriter/user_boundary_history_rewriter.cc`）: `segments.resized()` のとき各文節キー長を `boundary_<profile>.db` に記録。
- `ZenzaiRewriter::Finish`（`src/rewriter/zenzai_rewriter.cc`）: `BuildSpanPromptInput` が `segments.segment(i).key()` から `PersonalNgramModel` 用の `reading_hiragana` と `reading_hash` を生成。
- `GruRewriter::Finish`（`src/rewriter/gru_rewriter.cc`）: `candidate(0).value`（表面形テキスト）を用いてオンライン学習。
- `UserHistoryPredictor`（`src/prediction/user_history_predictor.cc`）: `Attribute::NO_SUGGEST_LEARNING` が無ければ学習し、`Attribute::TYPING_CORRECTION` 時は `description` を出力しない。

このまま壊れた読み（例: `segment.key() == "てsと"`）で `Finish()` が走ると、**「てsと → テスト」が個人 N-gram や履歴 DB に汚染登録**されてしまいます。これを防ぐため、v1 では以下のルールを厳密に適用します。

### 7.1 補正候補確定時の学習保護ルール

1. **通常変換で補正候補（`Attribute::TYPING_CORRECTION`）が確定された場合**:
   - 補正候補の `candidate.key` および `candidate.content_key` には**修正後の正しい読み**（例: `"てすと"`）を格納します。
   - 元の壊れた `segment.key()`（`"てsと"`）が履歴 DB へ登録されるのを防ぐため、通常変換のタイポ補正候補には **`Attribute::NO_HISTORY_LEARNING | Attribute::NO_SUGGEST_LEARNING`** を付与するか、あるいは `UserSegmentHistoryRewriter::Finish` / `UserBoundaryHistoryRewriter::Finish` 側で `TYPING_CORRECTION` 時に壊れた `segment.key()` を使わないよう保護します。
   - **推奨**:
     - `UserSegmentHistoryRewriter` / `UserBoundaryHistoryRewriter`（Mozc 履歴 DB）への汚染を 100% 防ぐため、**`TYPING_CORRECTION` 候補には `NO_HISTORY_LEARNING | NO_SUGGEST_LEARNING` を付与**し（`segment_<profile>.db` に `"てsと"` が載るリスクを完全に遮断）、
     - 代わりに **`ZenzaiRewriter::Finish` と `GruRewriter::Finish` のみ**、`candidate.attributes & Attribute::TYPING_CORRECTION` を検知したら `segment.key()` ではなく **`candidate.key`（修正後の正しい読み）** を参照して `PersonalNgramModel` および `GruModel` を更新する設計にします（変換の文脈・表記学習は正しく反映され、壊れた読みハッシュも一切生成されない）。
2. **ライブ変換で Auto-Fix が確定した場合**:
   - 確定時にも同様に、`PersonalNgramModel` には修正後の正しい読み（`candidate.key`）のみを渡し、壊れた生入力では学習しません。

### 7.2 誤補正拒否・Revert 時の抑止キャッシュ

ユーザーが以下の行動を取った場合、その補正を「誤補正（False Positive）」とみなします。

1. **候補選択での拒否**: `TYPING_CORRECTION` 候補が上位提示（または Top-1）された状態で、ユーザーが元の入力に基づく別候補（`TYPING_CORRECTION` でない候補）を選択して確定した。
2. **確定直後の `Revert`**: タイポ補正を含む確定直後に取消操作（`Revert`）を実行した。
3. **ライブ変換での Space キャンセル**: ライブ変換 Auto-Fix 直後に Space を押して元入力側の候補を選び直した。

**抑止の振る舞い（v1）**:
- 拒否された `(raw_romaji_span, original_reading, suggested_reading)` を、セッション内の LRU 抑止マップ（例: 最大 256 エントリ）に記録します。
- 同一セッション内で同じ生入力／元読みが現れた場合、該当 `suggested_reading` の自動補正および上位昇格を抑止します（手動展開の下位候補に留めるか、完全に抑止）。
- 統計情報（`ConversionStats`）に拒否カウントを記録し、閾値チューニングの指標にします。
- ※ 永続的な「ユーザー個人の打ち間違い癖の学習（受容傾向の保存）」は v2 以降の別仕様として切り離します。

---

## 8. 設定パラメータ・統計・UI 仕様

### 8.1 `mozenz_config.ini` / `GruPenaltyConfig`（`src/config/gru_config.{h,cc}`）

既存設定と同様、プロファイル継承・ホットリロード・環境変数オーバーライドに対応させます。

| INI キー名 | 型 | 既定値 | 説明 |
| :--- | :--- | :--- | :--- |
| `enable_typo_correction` | `bool` | `true` | ローマ字打鍵ミス検知・修正機能の有効/無効 |
| `enable_live_typo_correction` | `bool` | `true` | ライブ変換中の高確信度 Auto-Fix の有効/無効 |
| `enable_typo_context_detection` | `bool` | `true` | Stage 2（GRU/Zenzai 文脈スコア異常検知）の有効/無効 |
| `enable_typo_live_alert` | `bool` | `true` | ライブ変換 Auto-Commit 前の曖昧タイポ警告（`LiveAlert`）の有効/無効 |
| `typo_max_edit_distance` | `int32_t` | `2` | 最大編集距離（1 または 2。ライブ変換は内部上限で安全制御） |
| `typo_edit_cost_weight` | `double` | `2400.0` | キー配列編集コストに乗じるペナルティ重み $\lambda_{\text{edit}}$ |
| `typo_trigger_viterbi_cost` | `int32_t` | `7500` | Stage 1 が発火する Viterbi コスト閾値 |
| `typo_context_trigger_log_prob_per_char` | `double` | `-3.4` | Stage 2 が発火する 1 文字あたり対数確率閾値（非空左文脈下、実測調整済） |
| `typo_auto_fix_margin` | `double` | `1800.0` | ライブ変換で自動補正を許可する最小スコア改善幅 $\theta_{\text{auto}}$ |
| `typo_alert_margin` | `double` | `600.0` | ライブ変換 Auto-Commit で警告を出す最小スコア改善幅 $\theta_{\text{alert}}$ |
| `typo_suggest_margin` | `double` | `1500.0` | 通常変換候補に提示する最小スコア改善幅 $\theta_{\text{suggest}}$ |
| `typo_live_budget_ms` | `int32_t` | `5` | ライブ変換中の探索タイムアウト予算（ms） |
| `typo_max_viterbi_candidates_live` | `int32_t` | `4` | ライブ変換時に `ImmutableConverter` へ渡す最大読み候補数（実測 `P95 <= 5 ms`） |
| `typo_max_viterbi_candidates_conv` | `int32_t` | `8` | 通常変換（Space）時に `ImmutableConverter` へ渡す最大読み候補数 |
| `typo_enable_zenzai_refinement` | `bool` | `true` | 通常変換時に選ばれた Top-1 修正読みの漢字表記を Zenzai で仕上げるか |

**プロファイル別プリセット差分案**:
- **`coding`**:
  - `enable_typo_context_detection = false`（または `typo_auto_fix_margin` を高めに引き上げ）
  - 未確定 ASCII 残存時も英字識別子との誤爆を避けるため保守的閾値を適用

### 8.2 変換統計の拡張（`src/config/conversion_stats.{h,cc}`）

`ConversionStats` に `TypoCorrectionStats` を追加し、`conversion_stats.json` へ保存します。
- `detected_count`: 異常検知が発火した回数
- `suggested_commit_count`: 通常変換でタイポ修正候補が確定された回数
- `live_auto_fixed_count`: ライブ変換 Auto-Fix がそのまま確定された回数
- `rejected_count`: ユーザーがタイポ修正候補を拒否（元候補選択または `Revert`）した回数
- `live_alert_triggered_count`: 曖昧タイポで `LiveAlert` が発火した回数

### 8.3 GUI 設定画面（Phase 3）

Qt 設定ダイアログ（`src/gui/config_dialog/`）の「Mozenz設定」または「ビームサーチ・ペナルティ」タブに、タイポ補正の ON/OFF・ライブ変換自動補正 ON/OFF・感度プリセット（または閾値）および統計表示を追加します（Phase 1〜2 の間は `mozenz_config.ini` 先行で運用可能とします）。

---

## 9. 段階的 3 フェーズ実装計画と検証・評価基準

### Phase 1：コア探索基盤・通常変換・学習保護・評価＆実測ベンチマーク（先行）
- **主な成果物**:
  - `TypoCorrector`（QWERTY 2D 距離・ドメイン制約付き Trie 誘導ビーム・`DictionaryInterface` 事前フィルタ・予算付き局所 `ImmutableConverter`・GRU 読み選択）の新設
  - `ComposerData` への `table()` アクセサ追加（必要最小限）
  - 通常変換（Space）への Stage 1（構造破綻）・Stage 2（GRU/Zenzai スコア異常時の読み探索）・Zenzai Top-1 表記仕上げ（Stage C2）の統合、英語完全一致優先協調、`TYPING_CORRECTION` 候補出力＆ラベル表示
  - `ZenzaiRewriter::Finish` / `GruRewriter::Finish` / 履歴保護の実装（学習汚染防止＋拒否語抑止）
  - `GruPenaltyConfig` / `mozenz_config.ini` の基本設定追加
- **評価テスト＆マイクロベンチマーク（Phase 2 着手前のゲート）**:
  - 典型ローマ字タイポ 100〜200 ケース（5分類網羅）＋正常文・技術用語・固有名詞・英単語混在 100〜200 ケースのユニット／統合評価テストを作成
  - **実測ベンチマーク**: CPU 環境で「Trie 誘導生成」「`DictionaryInterface` フィルタ」「`ImmutableConverter` 4〜6 回 / 8〜10 回」「GRU 読み比較」「Zenzai Top-1 仕上げ」の各実測レイテンシ（P50 / P95）を計測し、`typo_live_budget_ms` や最大候補数・Stage 2 起動条件を実測値ベースで確定させてから Phase 2 へ進む

### Phase 2：ライブ変換統合（予算ガード付き Stage 1/2 Auto-Fix）
- **主な成果物**:
  - Phase 1 の実測値に基づき確定した上限・予算での `GruRewriter` ライブ変換（毎打鍵：Stage 1 ＋ 残予算内の明確な Stage 2 Auto-Fix、追加 Zenzai なし）統合
  - `Backspace` / `Space` 元復元保証・LRU キャッシュ、`coding` 等プロファイル別プリセット調整と結合テスト

### Phase 3：LiveAlert UI 拡張・GUI 設定・統計
- **主な成果物**:
  - `LiveAlertSpanDiff`（`segments.h`）および `Preedit::LiveAlertDiff`（`commands.proto`）の拡張、`ReviewLiveAutoCommit` への曖昧タイポ警告統合
  - Win32 / macOS / Linux GNOME 拡張でのタイポ警告カード表示対応
  - `ConversionStats` 拡張と Qt `config_dialog` への UI 追加

### 受け入れ基準（チューニング目標値）

| 指標 | 目標基準 |
| :--- | :--- |
| **構造破綻型（未確定子音残存等）復元率** | Top-1 正答率 **85% 以上** / Top-3 **95% 以上** |
| **有効ひらがな化け型（Stage 2）復元率** | Top-3 提示率 **70% 以上**（1〜2 編集距離の主要語） |
| **正常文・固有名詞・技術語の誤検知率** | **1% 未満**（ライブ変換 Auto-Fix の誤発火は **0.2% 未満**） |
| **通常変換オーバーヘッド** | 正常入力時は **0 ms**（未発火）、発火時は **+15 ms 以内**（Stage 1+GRU） |
| **ライブ変換オーバーヘッド** | 正常入力時は **0 ms**、発火時は探索予算 **`<= 5 ms`** 厳守 |

### Phase 1 実測キャリブレーション結果（`-c opt` / `OssDataManager` + `models/grumodel.bin` / `typo_eval_bench --bench_reps=10`）

| 計測項目 | 実測結果 | 備考・目標比較 |
| :--- | :--- | :--- |
| **Stage 1（構造・打鍵ミス 105 例全体）** | **Top-1: 80/105 (76.2%) / Top-3: 86/105 (81.9%)** | `cat2` 84.0%/92.0%, `cat3` 85.0%/90.0%, `cat5` 90.0%/90.0%, `cat1` 75.0%/80.0%, `cat4` 45.0%/55.0%（※空文脈の正当な辞書語 `消して`/`東風`/`悲観`/`ありがと` 等を含む） |
| **Stage 2（文脈依存有効ひらがな 20 例）** | **Top-1: 15/20 (75.0%) / Top-3: 15/20 (75.0%)** | 目標 Top-3 **70% 以上**を達成 |
| **誤検知率（正常・固有名詞・コード・英単語・文脈付 125 例）** | **Any: 0/125 (0.00%) / Top-1: 0/125 (0.00%)** | 目標 **1% 未満**を達成 |
| **正常入力レイテンシ増分（`StartConversion`）** | **mean +0.155 ms / p50 +0.009 ms / p95 -0.439 ms** | 目標 **~0 ms** を達成（Baseline mean 2.425 ms） |
| **Stage 1 発火時レイテンシ増分（`StartConversion`）** | **mean +5.698 ms / p50 +5.363 ms / p95 +9.645 ms** | 目標 **+15 ms 以内**を達成 |
| **Stage A Trie ビーム単体（`beam=64`）** | **1-edit mean 0.041 ms / 2-edit mean 0.219 ms** | p95: 0.073 ms / 0.396 ms |
| **Live 予算モード（`CorrectSegmentSpan` 1-edit, `K=4`, 5 ms 予算）** | **mean 2.654 ms / p50 2.465 ms / p95 4.969 ms** | 目標 **P95 <= 5 ms** を達成 |
| **Conv モード（`CorrectSegmentSpan` 2-edit, `K=8`）** | **mean 5.798 ms / p50 5.372 ms / p95 11.724 ms** | 目標 **<= 15 ms** を達成 |
