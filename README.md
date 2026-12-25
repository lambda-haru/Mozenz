# [Mozenz](https://github.com/lambda-haru/Mozenz)

[![Linux](https://github.com/lambda-haru/Mozenz/actions/workflows/linux.yaml/badge.svg)](https://github.com/lambda-haru/Mozenz/actions/workflows/linux.yaml)
[![macOS](https://github.com/lambda-haru/Mozenz/actions/workflows/macos.yaml/badge.svg)](https://github.com/lambda-haru/Mozenz/actions/workflows/macos.yaml)
[![Windows](https://github.com/lambda-haru/Mozenz/actions/workflows/windows.yaml/badge.svg)](https://github.com/lambda-haru/Mozenz/actions/workflows/windows.yaml)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

**Mozenz** は、オープンソース日本語入力エンジン [Mozc](https://github.com/google/mozc) に **Zenzai（`zenz-v3.2` / `llama.cpp`）** と **超軽量 GRU ニューラル言語モデル** のハイブリッド変換、リアルタイム・ライブ変換、ローマ字タイポ補正、オンライン個人学習を統合した独立日本語入力システムです。

<!-- TODO: ライブ変換・Live Alert・Shift+Space 切替のデモ GIF を docs/images/demo-live-conversion.gif に配置してください -->
![Mozenz ライブ変換 & Live Alert デモ](docs/images/demo-live-conversion.gif)

---

## 主な特徴

- **Zenzai + GRU ハイブリッド変換 & ライブ変換・Live Alert**
  入力中は超軽量な GRU がリアルタイムにライブ変換し、文節固定や自動確定のタイミングで Zenzai が文脈を検証します。変換候補に差異や誤打の疑いがある場合は **Live Alert カード** で通知し、`Shift+Space` でその場で候補を切り替えられます。通常変換（`Space`）でも Zenzai と GRU の協調により高精度かつ軽快に変換します。
- **ローマ字タイポ補正 & 英語自動フォールバック**
  母音抜け・隣接キー誤打・打ち順入れ替え・二重打ちなどのローマ字ミスを自動検出・補正します（QWERTY / Dvorak / Colemak / 大西配列・カスタム配列対応）。また、日本語モードのまま英単語を入力しても自動で英単語を復元します（例: `mergesuru` → `merge` + `する`）。
- **文脈プロファイル & アプリ/ウィンドウ自動切替・インラインコマンド**
  `default` / `business` / `coding` / `casual` / `creative` / `instant` の 6 種の組み込みプロファイルに加え、カスタムプロファイルの作成・削除に対応。アプリやウィンドウ単位で自動切替でき、変換操作だけで切り替えられるインラインコマンドも備えています。
- **使うほど馴染むオンライン個人学習 & インスタント速習**
  確定履歴から GRU と Zenzai 個人 N-gram をオンライン学習し、プロファイルごとに履歴 DB と学習データを完全分離します。1 回の確定で即座に記憶する **インスタント速習モード** や、誤確定直後の `Revert` ロールバックにも対応しています。
- **モダン設定画面 & 5 段階パフォーマンスプリセット**
  ライト / ダークテーマ対応の 4 ページ構成サイドバー UI を採用。「超軽量」から「最高精度」までの **5 段階スライダー** で PC 性能や好みに合わせて簡単に調整でき、さらに細かい調整を行いたい方向けの 9 タブ詳細設定も用意しています。
- **マルチプラットフォーム & 完全独立共存**
  Windows / macOS（SwiftUI 専用 UI・Metal 対応）/ Linux（Fcitx5 サーバーレス直結・GNOME Shell 拡張対応）に対応。設定・識別子・モデル配置先が独立しているため、標準 Mozc や MoGRU と同一環境にそのまま共存できます。

---

## インストール

[Releases](https://github.com/lambda-haru/Mozenz/releases) からお使いの OS に合わせたパッケージをダウンロードして実行してください（ビルド不要・GRU + Zenzai GGUF モデル同梱）。

### Windows
`Mozenz-windows-x64.msi`（ARM64 環境は `Mozenz-windows-arm64.msi`）を実行してインストールします。
ZIP 版（`Mozenz-windows-*.zip`）を展開し、付属の `install.ps1` を実行して導入することも可能です。

### macOS
`Mozenz-macOS-arm64.pkg` を実行してインストールします。
ZIP 版（`Mozenz-macOS-arm64.zip`）を展開し、付属の `install.sh` を実行して導入することも可能です。

### Linux (Fcitx5)
`Mozenz-linux.zip` を展開し、付属の `install.sh` を実行してください（`sudo` 不要・`~/.local` に導入されます）。

```bash
unzip Mozenz-linux.zip
cd Mozenz-linux
./install.sh
```

---

## クイックスタート（まず試してほしいこと）

インストール後、入力ソースで **Mozenz** を選んだら、まずは次の 3 ステップを試してみてください。

### 1. そのまま入力して「ライブ変換 & Live Alert」を体験する
文字を打ち進めるだけで、リアルタイムに自然な日本語へ自動変換されます。
- 長めの文を入力して文節が固定されるとき、Zenzai の検証で別案やタイポ疑いが見つかると **Live Alert カード** が表示されます。
- そのまま **`Shift+Space`** を押すと、通常変換モードに入らずに GRU 候補と Zenzai 候補をその場で切り替えられます。
- 細かく候補を選びたいときは、いつものように **`Space`** で通常変換へ移行できます。

### 2. 変換操作だけで設定を変える「インラインコマンド」を試す
通常変換（`Space`）で次のキーワードを変換・確定すると、設定画面を開かずにその場で切り替えられます。
- `ぷろふぁいる`（または `profile`）: プロファイル切替・現在のアプリの自動登録・ウィンドウ記憶の解除
- `えんじん`（または `ぜんざい` / `engine`）: 変換エンジンモード切替（`auto` / `zenzai` / `gru`）
- `いんすたんと`（または `instant`）: インスタント速習モードの ON / OFF

<!-- TODO: 「ぷろふぁいる」や「えんじん」のインラインコマンド候補スクリーンショットを docs/images/inline-command.png に配置してください -->
![インラインコマンド候補](docs/images/inline-command.png)

### 3. 設定画面で 5 段階プリセットを自分の PC に合わせる
GUI 設定ツール（Windows: プロパティ / macOS: 環境設定 / Linux: Fcitx5 設定）を開き、サイドバーの **「AI・ライブ変換」** から 5 段階のパフォーマンスプリセット（`UltraLight` 〜 `MaxAccuracy`）を選べます。
- 変更は再起動不要で即座に反映されます。
- さらに細かなパラメータやモデル差し替えを行いたい場合は、サイドバーの **「詳細設定...」** から 9 タブ構成のエキスパート設定を開けます。

---

## 詳細ドキュメント & 設定ファイルの場所

より詳しい機能解説や設定項目・環境変数の一覧は、以下のドキュメントを参照してください。

- **[詳細機能ガイド (`docs/features.md`)](docs/features.md)**: ライブ変換・Live Alert・タイポ補正・英語自動フォールバック・GRU Proxy-Tuning・オンライン学習・プロファイル管理・インラインコマンド・統計ログ・プラットフォーム固有機能の詳細
- **[設定・環境変数リファレンス (`docs/configurations.md`)](docs/configurations.md)**: `mozenz_config.ini` の全設定キー・デフォルト値・5 段階プリセット対応表・組み込みプロファイル一覧・環境変数オーバーライド

### 設定ファイル・モデル配置先

| 項目 | Linux | macOS | Windows |
| :--- | :--- | :--- | :--- |
| 設定・学習データ保存先 | `~/.config/mozenz/`<br>(`$XDG_CONFIG_HOME/mozenz/`) | `~/Library/Application Support/Mozenz/` | `%USERPROFILE%\AppData\LocalLow\Mozenz\` |
| 設定ファイル | `mozenz_config.ini` | `mozenz_config.ini` | `mozenz_config.ini` |
| 同梱モデル配置先 | `~/.local/share/mozenz/models/` | `/Library/Input Methods/Mozenz.app/Contents/Resources/models/`<br>*(または `~/Library/Input Methods/...`)* | `C:\Program Files\Mozenz\models\` |

> `mozenz_config.ini` の編集は最短 1 秒間隔で自動検知・ホットリロードされます。また、設定ディレクトリ・識別子・モジュール名はすべて独立しているため、標準 Mozc や MoGRU と安全に共存できます。

---

## 開発者向け

<details>
<summary>ソースコードから自前ビルドする場合</summary>

```bash
# 1. Zenzai GGUF モデル（small / xsmall）を models/ にダウンロード & SHA-256 検証
python3 scripts/download_zenzai_models.py --models small,xsmall

# 2. ビルド
# Linux (Fcitx5・サーバーレス直結)
cd src
bazelisk build -c opt //unix/fcitx5:fcitx5-mozenz.so //gui/tool:mozc_tool --//unix/fcitx5:use_server=False

# macOS
cd src
bazelisk build package --config release_build

# Windows (MSVC)
cd src
bazelisk build package --config release_build
```

</details>

---

## ライセンス & 謝辞

- 本プロジェクトは [Google Mozc](https://github.com/google/mozc) をベースにしています。
- **Mozenz (旧 MoGRU) 拡張コード**: Copyright (c) 2026 Haruhiro Obora ([BSD 3-Clause](LICENSE))
- **Zenzai ニューラルかな漢字変換モデル (`zenz-v3.2-small` / `zenz-v3.2-xsmall`)**: Keita Miwa, Naoki Takahashi / azooKey ([Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0))
- **llama.cpp**: Georgi Gerganov and contributors ([MIT License](https://opensource.org/licenses/MIT))
- **Mozc オリジナルコード**: Google LLC ([BSD 3-Clause](LICENSE))
- **Fcitx5 モジュール**: CSSlayer and The Fcitx Team ([LGPL-2.1+ / GPL-2.0+](src/unix/fcitx5/org.fcitx.Fcitx5.Addon.Mozc.metainfo.xml.in))
