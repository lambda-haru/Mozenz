# Mozenz 詳細機能ガイド

このドキュメントでは、Mozenz に搭載されている変換エンジン・ライブ変換・タイポ補正・プロファイル・学習機能・GUI 設定画面などの詳細な仕様と使い方を解説します。

設定キーの一覧やデフォルト値・環境変数オーバーライドについては [configurations.md](configurations.md) を参照してください。

---

## 1. Zenzai + GRU ハイブリッド適応変換

Mozenz は、Mozc 本体の形態素解析（Viterbi）に加え、**Zenzai（`zenz-v3.2` / `llama.cpp`）** と **文字単位 GRU ニューラル言語モデル（GRU Scorer）** の 2 つのニューラルエンジンを統合しています。

### エンジンモード（`neural_engine_mode`）
- **`auto`（デフォルト）**: 通常変換とライブ変換それぞれに最適な形で Zenzai と GRU を組み合わせます。
  - **通常変換（`Space` 等）**: Zenzai を優先使用し、GRU の Top-1 変換結果をドラフトとした **Speculative Verification（投機的検証）** により、高精度かつ高速な文脈変換を行います。
  - **ライブ変換**: 1 打鍵ごとに超軽量な GRU で即座に応答し、前文節の固定時および段階的自動確定の直前に Zenzai による品質検証（`ReviewLiveAutoCommit`）を行います。
- **`zenzai`**: モデルが利用可能な場合、常に Zenzai を優先使用します。
- **`gru`**: Zenzai を使わず、超軽量な GRU のみで動作します（低スペック環境やバッテリー消費を抑えたい場合に最適）。

### Zenzai バッチリランキング & GRU Proxy-Tuning（$\Delta_{\text{GRU}}$）
- **バッチ対数確率スコアリング（`ScoreCandidates`）**: `llama.cpp` 上で複数候補の対数確率をまとめて評価し、Zenzai スコア重み（`zenzai_score_weight = 1200.0`）でリランキングします。
- **GRU Proxy-Tuning（`enable_zenzai_gru_delta = true`）**: 個人学習済みの GRU とベース GRU のスコア差分（$\Delta_{\text{GRU}}$）を Zenzai のリランキングに加算（`zenzai_gru_delta_weight = 400.0`）することで、Zenzai の高い文脈理解力と GRU のオンライン個人学習を両立します。
- **条件付き生成フォールバック（`enable_zenzai_generation_fallback = true`）**: 未知語や低確率な変換（Viterbi コストや文字あたり対数確率が閾値を超えた場合）に対して、Zenzai による自由生成をフォールバック候補として補完します。
- **インプロセス推論**: OpenMP ランタイム非依存の静的リンク構成で、CPU SIMD および macOS Metal アクセラレーション（`zenzai_gpu_layers = -1`）に対応します。GGUF モデル未配置時は自動的に GRU フォールバックで動作します。

---

## 2. ライブ変換の高度な制御 & Live Alert

入力と同時にリアルタイムでインライン自動変換を行います。

### 長文制御と自動確定
- **前文節固定（計算量抑制）**（`enable_live_conversion_prefix_freezing = true`, `live_conversion_length_threshold = 24`）: 確定ひらがな文字数が閾値に達すると前半分程度の文節を固定し、長文入力時の変換コストを抑えます。固定境界には全角スラッシュ `／` を表示でき、バックスペース等で固定部へ戻ると自動的に固定が解除され再変換されます。
- **段階的自動確定（Auto-Commit）**（`enable_live_conversion_auto_commit = false`）: 前文節が固定された状態で次のキー入力を行うと、固定済み文節を自動で確定し、ユーザー履歴・オンライン学習・変換統計へも反映します。
- **末尾ひらがな除外（遅延変換）**（`live_conversion_excluded_hiragana_characters = 0`）: 入力中ローマ字末尾だけでなく、直近 N 文字のひらがなをライブ変換対象から除外し、入力途中のちらつきを抑えます。
- **文節区切り `/` 表示**: 通常変換時（`show_segment_separator_in_conversion`）とライブ変換時（`show_segment_separator_in_live_conversion`）のそれぞれで文節区切り表示を切り替えられます。
- **通常変換への即時移行**: ライブ変換中に `Space` キーを押すと、即座に候補ウィンドウを開いて通常変換へ移行します。

### Zenzai 検証・Live Alert ウィンドウ・`Shift+Space` 候補切替
- **固定前 / 自動確定前 Zenzai 検証（`ReviewLiveAutoCommit`）**: 前文節の固定時または自動確定の直前に、Zenzai が GRU のライブ変換結果をバックグラウンド検証します。
- **優先エンジンの選択（`live_conversion_auto_commit_priority`）**:
  - `gru`（デフォルト）: GRU と Zenzai の結果に差異がある場合、GRU の出力を維持しつつ **Live Alert カード** で Zenzai 案を通知します。
  - `zenzai`: 差異がある場合、Zenzai の出力へ差し替えたうえで Live Alert カードでハイライト通知します。
  - 差異またはタイポ疑いのアラートが出ている間は、誤確定を防ぐため自動確定が一時停止します。
- **`Shift+Space` によるその場での候補切替**: ライブ変換中に Live Alert が表示されているとき、`Shift+Space` を押すだけで通常変換モードに入らずに GRU 候補と Zenzai 候補をその場でトグルできます。
- **クロスプラットフォーム Live Alert UI**: フォーカスを奪わないフローティングカードで、現在アクティブな側（GRU / Zenzai）をハイライト表示（`active_side`）します。Windows（Win32 ネイティブウィンドウ）、macOS（SwiftUI ウィンドウ）、Linux（GNOME Shell 拡張のフローティング Preedit Overlay）に対応しています。

---

## 3. ローマ字タイポ検出・補正

`Composer` の生ローマ字入力スパン、キーボードの物理キー隣接距離、Mozc Viterbi、GRU Scorer、および Zenzai を組み合わせ、ローマ字の打ち間違いを自動検出・補正します（`enable_typo_correction = true`）。

### 対応する 5 種類の誤打パターン
1. **未変換子音の残留・母音抜け**（例: `testo` → `tesuto`）
2. **隣接キーの誤打（置換）**（例: `hwnkan`、`nihin`）
3. **隣接キーの打ち順入れ替え（転置）**（例: `ktoo`、`dseu`、`hsimasu`）
4. **文字抜け（削除）**（例: `kou` → `kyou`、`zashi` → `zasshi`）
5. **二重打ち（挿入）**（例: `aarigato`、`zassshi`）

### トリガーと動作
- **2 段階トリガー**:
  - **Stage 1（構造異常検出）**: 未変換 ASCII の残留や高い Viterbi コスト（`typo_trigger_viterbi_cost = 5000`）を検知。
  - **Stage 2（文脈異常検出・オプション）**: 文字列としては成立しているが文脈上不自然な場合を GRU 対数確率で検知（`enable_typo_context_detection = false` デフォルト）。
- **通常変換**: 元の入力候補を残したまま、補正読み付きで修正候補を提示します。
- **ライブ変換**: 厳格なレイテンシ予算内（`typo_live_budget_ms = 5` ms）で高信頼度な誤打を自動修正します（`enable_live_typo_correction = true`）。確信度が中程度・曖昧な場合は、元の入力を壊さずに **Live Alert** でタイポ疑いを通知します（`enable_typo_live_alert = true`）。
- **キーボード配列 & カスタムローマ字テーブル対応**:
  - `typo_keyboard_layout` で `qwerty` / `dvorak` / `colemak` / `onishi` / `custom`（`typo_custom_keyboard_rows` で 3 段配列を指定）に対応。
  - カスタムローマ字テーブルの母音・拗音キー（`typo_custom_vowel_keys` / `typo_custom_yoon_keys`）は、空欄時にアクティブなテーブルから自動検出されます。

---

## 4. 英語自動フォールバック（Zenzai / GRU スコア統合）

- **構造異常時の英単語自動復元**: 日本語ローマ字入力のまま英単語を打って未変換 ASCII が残った場合や変換コストが閾値以上（`english_fallback_cost_threshold = 15000.0`, 最小単語長 `english_fallback_min_word_length = 3`）になった場合、内蔵の英単語辞書（`google-10000-english.txt`、外部ファイル利用可）から最長一致で英単語候補を生成し、必要に応じて文節の統合・分割を行います（例: `mergesuru` → `merge` + `する`）。
- **Zenzai / GRU スコアによる誤爆抑制 & 低コストかな英単語救済**（`enable_english_fallback_scoring = true`）:
  - **誤爆抑制**: 未変換 ASCII 残留のような強い構造異常は英語優先を維持しつつ、純かな成立・`w` 境界・カスタムローマ字記号などの曖昧なフォールバックは、読みなし文脈 Zenzai プロンプト（`[meta]\uEE02left\uEE07right\uEE01`）と GRU 文字 LM のハイブリッドスコアで検証し、日本語が自然であれば日本語候補へ戻します。
  - **低コストかな英単語の文脈救済（Stage 2）**: `code`（`こで`）・`note`（`のて`）・`mode`（`もで`）のように低コストな日本語かなとして成立してしまう英単語（デフォルト 4 文字以上、`english_fallback_low_cost_min_word_length = 4`）でも、日本語変換の文脈スコアが閾値以下になった文節／複数文節スパン（例: `の|てを` → `note` + `を`）に対して英単語候補を評価し、確信度に応じて Top-1 昇格（`english_fallback_promote_margin = 2.5`）または Top-2 提示（`english_fallback_suggest_margin = 0.5`）を行います。
  - **ライブ変換 & `ReviewLiveAutoCommit` 連携**: ライブ変換の毎打鍵（GRU）では厳しめのマージン（`english_fallback_live_promote_margin = 4.5`）でちらつきを抑えつつ、前文節固定／自動確定前の Zenzai 検証（`ReviewLiveAutoCommit`）で差異を検知した場合は Live Alert と `Shift+Space` 候補切替・`live_conversion_auto_commit_priority` に統合されます。
  - **履歴保護と文脈学習**: `UserSegmentHistory` にある日本語は保護され、スコア判定で生成された英単語候補を確定した場合は無文脈の `UserSegmentHistory` には保存せず、文脈付きの GRU オンライン学習および Zenzai `PersonalNgramModel` のみで学習します。
- **固定文節境界の尊重**: 英語フォールバック候補を除き、ユーザーが固定した文節境界を不用意にまたがないよう制御されます。
- **ライブ変換対応**（`enable_live_conversion_english_fallback = true`）: ライブ変換中でも英単語フォールバックが機能します。
- **ユーザー追加英単語 & 大文字小文字保持**: GUI・`mozenz_config.ini`（`user_english_words`）・`user_english_words.txt`・環境変数 `MOZC_GRU_USER_ENGLISH_WORDS` で独自の英単語（社内用語や固有名詞など）を追加でき、大文字・小文字を含んだ表記を保持しつつスコア判定でもボーナス（`english_fallback_user_word_bonus = 3.0`）が加算されます。

---

## 5. GRU ニューラル変換・ペナルティ・再評価

- **文節区切り再編成（Resegmentation）**（`enable_resegmentation = true`, `resegment_threshold = 400.0`）: 3〜60 文字の変換に対し、形態素解析（Viterbi）の不自然な文節境界を GRU の文全体スコアで評価・再分割します。
- **文節移動・候補変更時の動的再評価（Focus 再ランキング）**: 複数文節の変換中に前の文節で別候補を選択すると、選択内容を文脈として後続文節の候補順位および文節区切りを動的に再計算します。先行確定テキスト（最大 32 文字）も文脈に利用されます。
- **文字種ペナルティ調整**: `katakana_multiplier = 1.30`, `hiragana_multiplier = 1.10`, `hiragana_length_power = 1.00`, 英数字・数値向けの `alphabet_multiplier = 2.00`, `emoji_penalty = 15000.0` で変換傾向を調整できます。1 文字のひらがな助詞はひらがなペナルティから自動免除されます。`alphabet_multiplier` は英字を含む候補および純粋な数値表記（`2`, `２`, `1,000`, `3.14` 等）に適用されます。
- **GRU スコア内訳表示**（`show_gru_score = false`）: 有効化すると候補ウィンドウの説明欄に `GRU:<score>[E:<combined_cost>]*` や履歴ボーナス `[HIST-<bonus>(x<count>)]` などのスコア内訳を表示します。

---

## 6. オンライン継続学習・履歴重み付け & インスタント速習モード

- **GRU 学習モード選択（`online_learning_mode`）**:
  - `output_only`（デフォルト）: 出力射影層のみを更新します。高速かつ一般的な日本語知識が壊れにくい方式です。
  - `full` / `full_bptt`: Embedding や GRU セルを含めた全層を BPTT で更新します。
- **Zenzai 個人 N-gram 学習（`enable_zenzai_personalization = true`）**: プロファイル別のトークン ID ベース `PersonalNgramModel`（`zenzai_user_ngram_<profile>.bin`）により、Zenzai の出力にも個人の変換傾向を反映します。
- **ユーザー文節履歴の使用回数スケーリング（`user_history_bonus = 1800.0`）**: 学習済み文節の使用回数を蓄積し、回数に応じてボーナスを対数スケール（1 回: `0.50x`, 2 回: `0.67x`, 4 回: `0.83x`, 8 回以上: `1.00x`）で段階的に強化します。
- **インスタント速習モード**（`enable_instant_mode = false`, `instant_learning_rate = 0.80`, `instant_max_weight_delta = 2.0`）: 出力層更新（`output_only`）への固定・重み変化量クランプ・即時ファイル保存を組み合わせることで、既存の言語能力を壊さずに **1 回の確定だけで即座に次回から最上位候補へ昇格** させやすくします。
- **忘却防止と安全な運用**:
  - **L2 アンカー正則化**（`online_learning_weight_decay = 0.001`）・勾配ノルムクリッピング・定期アトミック保存（`online_learning_save_interval = 5` 回ごと＋Sync 時）で重み崩壊を防止します。
  - **誤確定時の学習取り消し（Revert ロールバック）**: 確定直後に取消操作（`Revert`）を行うと、直前学習ステップのスナップショットを自動復元して GRU と Zenzai 個人 N-gram の誤学習を打ち消します。
  - **ベースモデルハッシュ照合**: 64-bit FNV-1a ハッシュにより、別のベースモデルへ切り替えた際に非互換な個人重みファイルが誤読込されるのを防ぎます。
  - **シークレットモード保護**: シークレットモード時はオンライン学習を自動でスキップします。

---

## 7. 文脈プロファイル & アプリ/ウィンドウ連動自動切り替え

用途ごとにパラメータや学習状態を切り替えられる **6 種類の組み込みプロファイル** に加え、**プロファイルの自由な新規追加・複製・削除** に対応しています。

| プロファイル名 | 用途・特徴 | 主なプリセット調整内容 |
| :--- | :--- | :--- |
| `default` | 標準設定 | バランス重視のデフォルト値 |
| `business` | ビジネス文書向け | `zenzai_style=丁寧なビジネス文書`, `emoji_penalty=30000.0`, `katakana_multiplier=1.40`, `alphabet_multiplier=2.00`, `online_learning_rate=0.02`, `online_learning_weight_decay=0.005`, `resegment_threshold=800.0` |
| `coding` | 開発・技術文書向け | `zenzai_topic=プログラミング・技術`, `alphabet_multiplier=1.00`, `katakana_multiplier=1.10`, `english_fallback_cost_threshold=10000.0`, `online_learning_rate=0.08`, `resegment_threshold=500.0`, `enable_typo_context_detection=false`, `typo_auto_fix_margin=2400.0` |
| `casual` | チャット・SNS 向け | `zenzai_style=カジュアルな日常会話`, `emoji_penalty=0.0`, `katakana_multiplier=1.00`, `hiragana_multiplier=1.00`, `online_learning_rate=0.10` |
| `creative` | 創作・文芸向け | `zenzai_style=小説・文芸`, `gru_score_weight=1200.0`, `resegment_threshold=300.0`, `katakana_multiplier=1.20` |
| `instant` | 即時適応重視 | `enable_instant_mode=true`, `instant_learning_rate=0.80`, `instant_max_weight_delta=2.0`, `online_learning_rate=0.80`, `online_learning_mode=output_only` |

- **プロファイルの自由な追加 & 複製**: 設定画面の「プロファイル」ページ（または詳細設定の「Mozenz設定」タブ）の「**追加...**」から半角英数字（`_`, `-` 含む）で追加できます。新規作成時は現在表示中のプロファイル設定値が初期値として複製されます。`mozenz_config.ini` に `[profile.<名前>]` セクションを直接追記することでも作成可能です。
- **安全な削除 & データクリーンアップ**: `default` 以外のプロファイルは削除可能で、削除時に専用学習ファイル（`grumodel_user_<profile>.bin`, `zenzai_user_ngram_<profile>.bin`）と各種履歴 DB（`segment_<profile>.db`, `boundary_<profile>.db`, `.history_<profile>.db`）もまとめて消去できます。組み込みプロファイルを削除した場合は `deleted_profiles` に記録され、同じ名前を再追加することで初期値のまま復元できます。
- **学習・変換履歴の完全分離**: プロファイルごとに GRU 個人重み・Zenzai 個人 N-gram・Mozc 変換履歴 DB を完全分離して保存するため、用途ごとの変換癖が混ざりません。
- **アクティブアプリ連動切り替え**（`enable_app_profile_switching = true`, デフォルト `app_profile_map = "code:coding,cursor:coding,slack:business,discord:casual"`）: アクティブアプリ名（`gnome-shell` / `kwin_wayland` / `mutter` / `weston` / `xwayland` / `ibus-portal` 等のコンポジタ・プロキシは自動除外）、同梱 GNOME Shell 拡張機能（[`src/unix/gnome_extension/`](../src/unix/gnome_extension/README.md)）、または環境変数 `MOZENZ_APP_NAME` / `MOZC_CURRENT_APP` に応じて自動切替します。
- **ウィンドウごとのプロファイル記憶**（`enable_window_profile_memory = true`）: ウィンドウ内でインラインコマンドによりプロファイルを切り替えると、グローバル設定（`current_profile`）を上書きせず **そのウィンドウ専用** としてセッション内メモリに記憶します。フォーカスを別ウィンドウへ移すと各ウィンドウのプロファイルへ自動切替され、ウィンドウ終了時に自動クリーンアップされます（GNOME Wayland / X11 Fcitx5 / macOS `CGWindowID` / Windows TSF `HWND` 対応）。

---

## 8. インラインコマンド候補

通常変換中（誤確定防止のためライブ変換中は非表示）に以下の読みを入力して変換・確定すると、GUI を開かずに即時実行・設定更新が行われます。

| 読み・キーワード | 生成されるコマンド候補 | 動作 |
| :--- | :--- | :--- |
| `ぷろふぁいる` / `プロファイル` / `profile` | `Mozenz: プロファイル切替 [<profile>]`<br>*(有効な全プロファイル：組み込み & カスタム)* | ウィンドウ記憶有効かつウィンドウ ID 取得時は現在ウィンドウのみ切替・記憶（無効/未取得時は `current_profile` を切替・保存） |
| 同上（現在ウィンドウに記憶あり） | `Mozenz: このウィンドウのプロファイル記憶を解除` | 現在のウィンドウの手動記憶を解除し、アプリ登録 / デフォルト設定へ戻す |
| 同上（アクティブアプリ名取得可能時） | `Mozenz: 現在のアプリ (<app>) を [<profile>] に登録` | 現在のアプリを指定プロファイルへ自動登録し、現在ウィンドウの手動記憶を解除 |
| `えんじん` / `エンジン` / `engine` / `ぜんざい` / `zenzai` | `Mozenz: エンジン切替 [auto]` / `[zenzai]` / `[gru]` | ハイブリッド適応ルーティングのエンジンモードを即時切替 |
| `いんすたんと` / `インスタント` / `instant` | `Mozenz: インスタント速習モード ON` / `OFF` | インスタント速習モードのトグル |

---

## 9. モダン GUI 設定画面 & 詳細設定

### メイン設定画面（4 ページ・サイドバー UI）
設定ツールはライト / ダークテーマ自動対応のサイドバー UI を採用しており、変更は再起動不要で即座に反映されます。

1. **基本・入力**（`Basics & Input`）: ローマ字/かな入力切替、句読点・入力スタイル、Shift 解放時の即座な日本語復帰、OS 関連設定
2. **AI・ライブ変換**（`AI & Live`）: **5 段階 Compute Tier スライダー**（`UltraLight` / `Light` / `Balanced` / `HighQuality` / `MaxAccuracy` + カスタム自動判定）、ライブ変換・タイポ補正・英語フォールバックなどの主要トグル
3. **プロファイル**（`Profiles`）: プロファイルの選択・追加・削除、アプリ自動切替マッピング表
4. **辞書・学習**（`Dictionary & Learning`）: 辞書ツール起動、学習機能の ON/OFF、変換正確率統計の閲覧・リセット

### 詳細設定ダイアログ（9 タブ・エキスパート向け）
サイドバーの「**詳細設定...**」から開ける 9 タブ構成のダイアログには、Mozenz 専用の 3 つの詳細タブが含まれています：

1. **Mozenz設定**: Zenzai 統合パラメータ（エンジンモード・プロンプトバージョン・タイムアウト・スレッド/GPU レイヤー・プロファイル別 Topic/Style・バッチリランク/Proxy-Tuning/生成フォールバック）、ライブ変換制御、タイポ補正詳細、ユーザー追加英単語、モデルファイル指定、エンジン別統計
2. **ビームサーチ・ペナルティ**: GRU スコア重み、文字種別ペナルティ、文節再分割、英語フォールバック閾値、GRU スコア表示切替
3. **モデル・学習**: オンライン継続学習の学習率・学習モード・L2 正則化、インスタント速習モード、個人学習モデル（GRU + Zenzai 個人 N-gram）のリセット

### Zenzai / 高精度 GRU モデルの切り替え
- **Zenzai GGUF モデル**: 標準ではモデルディレクトリから `zenz-v3.2-small-Q5_K_M.gguf`（未配置時は `zenz-v3.2-xsmall-Q5_K_M.gguf`）を自動検出します。`zenzai_model_path` で任意モデルへ差し替え可能です。
- **GRU 高精度モデル（$H=256$）**: 「AI・ライブ変換」のプリセットで `HighQuality` 以上を選ぶか、詳細設定の「Mozenz設定」タブでベースモデル `grumodel_new.bin` と文字辞書 `chardata_new.bin` をセットで指定します（再起動不要）。

---

## 10. 変換正確率統計 & 詳細履歴ログ

- **変換正確率統計**（`enable_conversion_stats = true`）: ライブ変換正確率、Space 変換の Top-1 正確率（文単位 / 文節単位）、文節リサイズ回数、総確定回数・総文字数、および **Zenzai / GRU ルーティング回数・Zenzai 使用率（`ZenzaiUsageRate`）・Speculative Verification ヒット率（`SpeculativeHitRate`）** を集計し、`conversion_stats.json` に自動保存します。
- **詳細変換履歴ログ**（`enable_conversion_history_log = false`）: 有効化すると確定ごとの変換履歴を設定ディレクトリ内の `conversion_history.tsv` へ追記保存します。

---

## 11. 入力体験の改善・プラットフォーム固有機能 & 完全独立共存

- **Shift キー解放時の即座なローマ字復帰**（`enable_shift_immediate_japanese_return = true`）: Shift キーを押して一時的に半角英数（ASCII）モードへ入った後、Shift を離して次の英字を入力すると即座に元のローマ字入力モードへ復帰します。
- **句読点の統一と学習正規化**: カスタムローマ字テーブル使用時も句読点設定（`、` / `。`・`，` / `．` 等）に準拠し、辞書参照時は数値間を除いて出力スタイルを維持します。GRU 学習・推論内部（`CharIndex`）でも `,`/`.`/`，`/`．`/`､`/`｡` を `、` / `。` へ統一正規化します。
- **macOS SwiftUI 専用 UI & Metal アクセラレーション**: SwiftUI ベースのネイティブ候補ウィンドウ・用例情報（Infolist）ウィンドウ・Live Alert ウィンドウを備え、`zenzai_gpu_layers = -1` により `llama.cpp` Metal オフロードを自動利用します。
- **Linux（Fcitx5）サーバーレス直結動作**: `use_server=False` により別プロセスの `mozc_server` を立てずにインプロセスで動作し、`config1.db` と `mozenz_config.ini` のタイムスタンプ（mtime）監視により設定変更を自動リロードします（OpenMP ランタイム非依存ビルド）。GNOME + Wayland 環境では同梱の GNOME Shell 拡張機能により、アプリ/ウィンドウ自動切替とフローティング Live Alert 表示に対応します。
- **SIMD / FP16 高速化**: x86_64（AVX2 + FMA）および ARM64（NEON + ARMv8.2-A FP16）によるベクトル演算・FP16 推論・入力ゲート事前計算に対応しています（環境変数 `MOGRU_DISABLE_FP16=1` で GRU FP16 推論を無効化可能）。
- **完全独立 & 共存仕様（Mozc / MoGRU 対応）**:
  - **Linux Fcitx5**: 独立したアドオン/IM（トレイ表示 `あ(Z)`）、`mozenzState`、GNOME Shell 拡張 UUID（`mozenz-app-tracker@lambda-haru.github.io`）、専用設定ディレクトリ（`~/.config/mozenz/`）を使用。
  - **macOS**: 独立したアプリ名・Bundle ID（`org.mozenz.inputmethod.Japanese`）・LaunchAgents・設定ディレクトリを使用。
  - **Windows**: Mozenz 固有の COM/TSF CLSID・Profile GUID・レジストリキー・IPC パイプ・`UpgradeCode` を持つため、標準 Mozc や MoGRU と同一環境に同時インストール・併用できます。
