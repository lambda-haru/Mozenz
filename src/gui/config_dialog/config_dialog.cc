// Copyright 2010-2021, Google Inc.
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
//     * Neither the name of Google Inc. nor the names of its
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

#include "gui/config_dialog/config_dialog.h"

#include <QApplication>
#include <QFont>
#include <QFrame>
#include <QGridLayout>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLocale>
#include <QMessageBox>
#include <QScrollArea>
#include <QStyle>
#include <QStyleHints>
#include <QTableWidgetItem>
#include <QVBoxLayout>
#include <algorithm>
#include <string>
#include <vector>

#include "client/client.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "gui/base/util.h"
#include "gui/config_dialog/advanced_config_dialog.h"
#include "gui/config_dialog/config_dialog_common.h"
#include "gui/config_dialog/modern_widgets.h"
#include "gui/config_dialog/settings_model.h"
#include "protocol/config.pb.h"

#if defined(__ANDROID__) || defined(__wasm__)
#error "This platform is not supported."
#endif  // __ANDROID__ || __wasm__

namespace mozc {
namespace gui {
namespace {

constexpr int kPreeditMethodSize = 2;

bool DetectJapaneseUi() {
  return QLocale::system().language() == QLocale::Japanese ||
         QLocale().language() == QLocale::Japanese;
}

QString LText(bool is_ja, const char* ja, const char* en) {
  return QString::fromUtf8(is_ja ? ja : en);
}

void UpdateBundledBadgeAndToggle(ToggleSwitch* toggle, QLabel* badge,
                                 BundledSettingState st, bool is_ja) {
  if (toggle != nullptr) {
    toggle->SetCheckedImmediate(st != BundledSettingState::kOff);
  }
  if (badge == nullptr) return;
  if (st == BundledSettingState::kPartialCustom) {
    badge->setText(LText(is_ja, "一部カスタム", "Partial"));
    SetBadgeTone(badge, "warning");
    badge->setVisible(true);
  } else {
    badge->setVisible(false);
  }
}

void SetPreeditComboFromProto(const config::Config& config, QComboBox* combo) {
  int index = static_cast<int>(config.preedit_method());
#ifdef _WIN32
  if (config.use_keyboard_to_change_preedit_method()) {
    index += kPreeditMethodSize;
  }
#endif  // _WIN32
  combo->setCurrentIndex(index);
}

void ApplyPreeditComboToProto(const QComboBox* combo, config::Config* config) {
  const int index = combo->currentIndex();
  if (index >= kPreeditMethodSize) {
    config->set_preedit_method(
        static_cast<config::Config_PreeditMethod>(index - kPreeditMethodSize));
    config->set_use_keyboard_to_change_preedit_method(true);
  } else {
    config->set_preedit_method(
        static_cast<config::Config_PreeditMethod>(index));
    config->set_use_keyboard_to_change_preedit_method(false);
  }
}

qreal SafePointSizeF(const QFont& f, qreal fallback = 10.0) {
  return f.pointSizeF() > 0.0 ? f.pointSizeF() : fallback;
}

void PopulateProfileComboDefaultFirst(
    QComboBox* combo,
    const std::map<std::string, GruPenaltyConfig>& working_profiles,
    bool is_ja) {
  if (combo == nullptr) return;
  combo->clear();
  if (working_profiles.find("default") != working_profiles.end()) {
    combo->addItem(
        QString::fromUtf8(FormatProfileDisplayName("default", is_ja).c_str()),
        QStringLiteral("default"));
  }
  for (const auto& kv : working_profiles) {
    if (kv.first == "default") continue;
    combo->addItem(
        QString::fromUtf8(FormatProfileDisplayName(kv.first, is_ja).c_str()),
        QString::fromUtf8(kv.first.c_str()));
  }
}

}  // namespace

ConfigDialog::ConfigDialog()
    : ConfigDialog(client::ClientFactory::NewClient()) {}

ConfigDialog::ConfigDialog(std::unique_ptr<client::ClientInterface> client)
    : client_(std::move(client)),
      is_ja_(DetectJapaneseUi()) {
  setObjectName(QStringLiteral("MainSettingsDialog"));
  Qt::WindowFlags flags = windowFlags();
  flags &= ~Qt::WindowContextHelpButtonHint;
  setWindowFlags(flags);
  setWindowModality(Qt::NonModal);

  resize(860, 700);
  setMinimumSize(700, 520);

#ifdef __APPLE__
  setWindowTitle(
      is_ja_ ? QString::fromUtf8("%1 環境設定").arg(GuiUtil::ProductName())
             : tr("%1 Preferences").arg(GuiUtil::ProductName()));
#else
  setWindowTitle(
      is_ja_ ? QString::fromUtf8("%1 設定").arg(GuiUtil::ProductName())
             : tr("%1 Settings").arg(GuiUtil::ProductName()));
#endif

  BuildUi();
  ApplyTheme();

#if QT_VERSION >= QT_VERSION_CHECK(6, 5, 0)
  if (QStyleHints* hints = QGuiApplication::styleHints()) {
    QObject::connect(hints, &QStyleHints::colorSchemeChanged, this,
                     [this](Qt::ColorScheme) { ApplyTheme(); });
  }
#endif

  ReloadFromDisk();

  config_watch_timer_ = new QTimer(this);
  QObject::connect(config_watch_timer_, &QTimer::timeout, this,
                   &ConfigDialog::OnCheckConfigModified);
  config_watch_timer_->start(1000);
}

void ConfigDialog::changeEvent(QEvent* event) {
  QDialog::changeEvent(event);
  if (!is_applying_theme_ &&
      (event->type() == QEvent::ApplicationPaletteChange ||
       event->type() == QEvent::ThemeChange ||
       event->type() == QEvent::PaletteChange)) {
    ApplyTheme();
  }
}

void ConfigDialog::ApplyTheme() {
  if (is_applying_theme_) return;
  is_applying_theme_ = true;
  const QString qss = BuildSettingsDialogStyleSheet(QApplication::palette());
  if (styleSheet() != qss) {
    setStyleSheet(qss);
  }
  is_applying_theme_ = false;
}

void ConfigDialog::BuildUi() {
  auto* root_layout = new QVBoxLayout(this);
  root_layout->setContentsMargins(0, 0, 0, 0);
  root_layout->setSpacing(0);

  auto* body_layout = new QHBoxLayout();
  body_layout->setContentsMargins(0, 0, 0, 0);
  body_layout->setSpacing(0);

  // Left sidebar
  auto* sidebar_pane = new QWidget(this);
  sidebar_pane->setObjectName(QStringLiteral("SidebarPane"));
  sidebar_pane->setFixedWidth(210);
  auto* sidebar_layout = new QVBoxLayout(sidebar_pane);
  sidebar_layout->setContentsMargins(14, 18, 14, 14);
  sidebar_layout->setSpacing(10);

  auto* brand_box = new QVBoxLayout();
  brand_box->setContentsMargins(6, 0, 6, 6);
  brand_box->setSpacing(2);
  auto* brand_title = new QLabel(GuiUtil::ProductName(), sidebar_pane);
  brand_title->setObjectName(QStringLiteral("SidebarBrandTitle"));
  QFont btf = brand_title->font();
  btf.setPointSizeF(SafePointSizeF(btf) + 4.0);
  brand_title->setFont(btf);
  auto* brand_sub = new QLabel(
      LText(is_ja_, "日本語入力システム", "Japanese Input"), sidebar_pane);
  brand_sub->setObjectName(QStringLiteral("SidebarBrandSubtitle"));
  QFont bsf = brand_sub->font();
  bsf.setPointSizeF(std::max(8.5, SafePointSizeF(bsf) - 1.5));
  brand_sub->setFont(bsf);
  brand_box->addWidget(brand_title);
  brand_box->addWidget(brand_sub);
  sidebar_layout->addLayout(brand_box);

  sidebar_nav_ = new QListWidget(sidebar_pane);
  sidebar_nav_->setObjectName(QStringLiteral("SidebarNav"));
  sidebar_nav_->setSpacing(2);
  sidebar_nav_->addItem(LText(is_ja_, "基本・入力", "Basics & Input"));
  sidebar_nav_->addItem(LText(is_ja_, "AI・ライブ変換", "AI & Live"));
  sidebar_nav_->addItem(LText(is_ja_, "プロファイル", "Profiles"));
  sidebar_nav_->addItem(LText(is_ja_, "辞書・学習", "Dictionary & Learning"));
  sidebar_layout->addWidget(sidebar_nav_, 1);

  auto* sidebar_divider = new QFrame(sidebar_pane);
  sidebar_divider->setObjectName(QStringLiteral("SettingDivider"));
  sidebar_divider->setFixedHeight(1);
  sidebar_layout->addWidget(sidebar_divider);

  advanced_settings_button_ = new QPushButton(
      LText(is_ja_, "詳細設定...", "Advanced Settings..."), sidebar_pane);
  advanced_settings_button_->setToolTip(
      LText(is_ja_,
            "すべての専門パラメータや従来の9タブ設定画面を開きます",
            "Open the full 9-tab configuration dialog with all expert options"));
  sidebar_layout->addWidget(advanced_settings_button_);
  QObject::connect(advanced_settings_button_, &QPushButton::clicked, this,
                   &ConfigDialog::OnOpenAdvancedSettings);

  body_layout->addWidget(sidebar_pane);

  // Right page stack
  page_stack_ = new QStackedWidget(this);
  page_stack_->addWidget(BuildBasicsPage());
  page_stack_->addWidget(BuildAiLivePage());
  page_stack_->addWidget(BuildProfilesPage());
  page_stack_->addWidget(BuildDictionaryLearningPage());
  body_layout->addWidget(page_stack_, 1);

  QObject::connect(sidebar_nav_, &QListWidget::currentRowChanged,
                   page_stack_, &QStackedWidget::setCurrentIndex);
  sidebar_nav_->setCurrentRow(0);

  root_layout->addLayout(body_layout, 1);

  // Bottom footer
  auto* footer_widget = new QWidget(this);
  footer_widget->setObjectName(QStringLiteral("FooterBar"));
  auto* footer_layout = new QHBoxLayout(footer_widget);
  footer_layout->setContentsMargins(16, 10, 16, 10);
  footer_layout->setSpacing(10);

  reset_defaults_button_ = new QPushButton(
      LText(is_ja_, "初期値に戻す", "Reset to defaults"), footer_widget);
  QObject::connect(reset_defaults_button_, &QPushButton::clicked, this,
                   &ConfigDialog::OnResetToDefaults);
  footer_layout->addWidget(reset_defaults_button_);
  footer_layout->addStretch(1);

  button_box_ = new QDialogButtonBox(
      QDialogButtonBox::Ok | QDialogButtonBox::Cancel | QDialogButtonBox::Apply,
      footer_widget);
  if (QPushButton* ok_btn = button_box_->button(QDialogButtonBox::Ok)) {
    ok_btn->setObjectName(QStringLiteral("PrimaryButton"));
    ok_btn->setText(LText(is_ja_, "OK", "OK"));
  }
  if (QPushButton* cancel_btn = button_box_->button(QDialogButtonBox::Cancel)) {
    cancel_btn->setText(LText(is_ja_, "キャンセル", "Cancel"));
  }
  if (QPushButton* apply_btn = button_box_->button(QDialogButtonBox::Apply)) {
    apply_btn->setText(LText(is_ja_, "適用", "Apply"));
    apply_btn->setEnabled(false);
  }
  QObject::connect(button_box_, &QDialogButtonBox::clicked, this,
                   &ConfigDialog::OnButtonBoxClicked);
  footer_layout->addWidget(button_box_);

  root_layout->addWidget(footer_widget);
}

QWidget* ConfigDialog::WrapInScrollPage(const QString& title,
                                        const QString& subtitle,
                                        QWidget* body) {
  auto* scroll = new QScrollArea(this);
  scroll->setObjectName(QStringLiteral("PageScrollArea"));
  scroll->setFrameShape(QFrame::NoFrame);
  scroll->setWidgetResizable(true);

  auto* contents = new QWidget(scroll);
  contents->setObjectName(QStringLiteral("PageScrollContents"));
  auto* layout = new QVBoxLayout(contents);
  layout->setContentsMargins(24, 20, 24, 24);
  layout->setSpacing(12);

  auto* title_label = new QLabel(title, contents);
  title_label->setObjectName(QStringLiteral("PageTitle"));
  QFont tf = title_label->font();
  tf.setPointSizeF(SafePointSizeF(tf) + 4.0);
  tf.setWeight(QFont::Bold);
  title_label->setFont(tf);
  layout->addWidget(title_label);

  auto* sub_label = new QLabel(subtitle, contents);
  sub_label->setObjectName(QStringLiteral("PageSubtitle"));
  sub_label->setWordWrap(true);
  layout->addWidget(sub_label);

  layout->addSpacing(4);
  if (body != nullptr) {
    body->setParent(contents);
    layout->addWidget(body);
  }
  layout->addStretch(1);

  scroll->setWidget(contents);
  return scroll;
}

QWidget* ConfigDialog::BuildBasicsPage() {
  auto* body = new QWidget();
  auto* layout = new QVBoxLayout(body);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setSpacing(10);

  // Section 1: Input & Keymap
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "入力方式とキー設定", "Input Method & Keymap"), body));
  auto* input_card = new SettingCard(body);

  auto* input_mode_wrap = new QWidget();
  auto* input_mode_row = new QHBoxLayout(input_mode_wrap);
  input_mode_row->setContentsMargins(0, 0, 0, 0);
  input_mode_row->setSpacing(8);
  input_mode_combo_ = new QComboBox();
  input_mode_combo_->addItem(LText(is_ja_, "ローマ字入力", "Romaji"));
  input_mode_combo_->addItem(LText(is_ja_, "かな入力", "Kana"));
#ifdef _WIN32
  input_mode_combo_->addItem(
      LText(is_ja_, "ローマ字入力 (切替可)", "Romaji (switchable)"));
  input_mode_combo_->addItem(
      LText(is_ja_, "かな入力 (切替可)", "Kana (switchable)"));
#endif  // _WIN32
  edit_roman_table_button_ =
      new QPushButton(LText(is_ja_, "編集...", "Edit..."));
  input_mode_row->addWidget(input_mode_combo_);
  input_mode_row->addWidget(edit_roman_table_button_);
  input_card->AddControlRow(
      LText(is_ja_, "入力方式", "Input mode"),
      LText(is_ja_, "ローマ字入力とかな入力を切り替え、ローマ字配列を編集できます",
            "Choose Romaji or Kana input and customize the Romaji table"),
      input_mode_wrap);

  auto* keymap_wrap = new QWidget();
  auto* keymap_row = new QHBoxLayout(keymap_wrap);
  keymap_row->setContentsMargins(0, 0, 0, 0);
  keymap_row->setSpacing(8);
  keymap_combo_ = new QComboBox();
  keymap_combo_->addItem(LText(is_ja_, "カスタム", "Custom keymap"));
  keymap_combo_->addItem(QStringLiteral("ATOK"));
  keymap_combo_->addItem(QStringLiteral("MS-IME"));
  keymap_combo_->addItem(LText(is_ja_, "ことえり", "Kotoeri"));
  edit_keymap_button_ = new QPushButton(LText(is_ja_, "編集...", "Edit..."));
  keymap_row->addWidget(keymap_combo_);
  keymap_row->addWidget(edit_keymap_button_);
  input_card->AddControlRow(
      LText(is_ja_, "キー設定の選択", "Keymap style"),
      LText(is_ja_, "変換・確定などのキー操作プリセットを選択します",
            "Select keybinding preset (MS-IME, ATOK, Kotoeri, or Custom)"),
      keymap_wrap);

  layout->addWidget(input_card);

  // Section 2: Punctuation, Symbols & Space
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "文字と記号のスタイル", "Characters & Punctuation"), body));
  auto* style_card = new SettingCard(body);

  punctuation_combo_ = new QComboBox();
  punctuation_combo_->addItem(QString::fromUtf8("、。"));
  punctuation_combo_->addItem(QString::fromUtf8("，．"));
  punctuation_combo_->addItem(QString::fromUtf8("、．"));
  punctuation_combo_->addItem(QString::fromUtf8("，。"));
  style_card->AddControlRow(
      LText(is_ja_, "句読点", "Punctuation style"),
      LText(is_ja_, "全角読点・句点の組み合わせを選択します",
            "Choose comma and period style"),
      punctuation_combo_);

  symbol_combo_ = new QComboBox();
  symbol_combo_->addItem(QString::fromUtf8("「」・"));
  symbol_combo_->addItem(QString::fromUtf8("[]／"));
  symbol_combo_->addItem(QString::fromUtf8("「」／"));
  symbol_combo_->addItem(QString::fromUtf8("[]・"));
  style_card->AddControlRow(
      LText(is_ja_, "記号", "Symbol style"),
      LText(is_ja_, "括弧と中黒・スラッシュの組み合わせを選択します",
            "Choose brackets and separator style"),
      symbol_combo_);

  space_form_combo_ = new QComboBox();
  space_form_combo_->addItem(
      LText(is_ja_, "入力モードに従う", "Follow input mode"));
  space_form_combo_->addItem(LText(is_ja_, "全角", "Fullwidth"));
  space_form_combo_->addItem(LText(is_ja_, "半角", "Halfwidth"));
  style_card->AddControlRow(
      LText(is_ja_, "スペースの入力", "Space input style"),
      LText(is_ja_, "スペースキーを押したときに入力される空白の幅を設定します",
            "Choose fullwidth or halfwidth space behavior"),
      space_form_combo_);

  layout->addWidget(style_card);

  // Section 3: Shift key behavior
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "Shift キー動作", "Shift Key Behavior"), body));
  auto* shift_card = new SettingCard(body);

  shift_mode_combo_ = new QComboBox();
  shift_mode_combo_->addItem(LText(is_ja_, "オフ", "Off"));
  shift_mode_combo_->addItem(LText(is_ja_, "英数", "Alphanumeric"));
  shift_mode_combo_->addItem(LText(is_ja_, "カタカナ", "Katakana"));
  shift_card->AddControlRow(
      LText(is_ja_, "Shift キーでの入力切替", "Shift key mode switch"),
      LText(is_ja_, "Shift を押しながら入力した文字を英数やカタカナに切り替えます",
            "Temporarily switch to Alphanumeric or Katakana while holding Shift"),
      shift_mode_combo_);

  shift_card->AddToggleRow(
      LText(is_ja_, "大文字入力後の記号・空白で日本語へ即復帰",
            "Immediately return to Japanese mode after Shift uppercase"),
      LText(is_ja_,
            "Shift+英字の入力後、次の記号やスペース入力ですぐにローマ字入力へ戻します",
            "Return to Japanese input on space or symbol right after Shift ASCII input"),
      &shift_immediate_return_toggle_);

  layout->addWidget(shift_card);

  // Section 4: Platform-specific items (macOS / Windows only)
  os_section_title_ = CreateSectionTitleLabel(
      LText(is_ja_, "システム連携", "System Integration"), body);
  os_card_ = new SettingCard(body);

#ifdef __APPLE__
  yen_sign_combo_ = new QComboBox();
  yen_sign_combo_->addItem(LText(is_ja_, "円記号 (¥)", "Yen Sign ¥"));
  yen_sign_combo_->addItem(LText(is_ja_, "バックスラッシュ (\\)", "Backslash \\"));
  os_card_->AddControlRow(
      LText(is_ja_, "¥キーで入力する文字", "Input from ¥ or backslash key"),
      LText(is_ja_, "JIS キーボードの ¥ キー押下時に入力する文字を選びます",
            "Choose character produced by the ¥ key"),
      yen_sign_combo_);
  os_card_->AddToggleRow(
      LText(is_ja_, "日本語入力では常に日本語キー配列を使う",
            "Always use Japanese keyboard layout for Japanese input"),
      LText(is_ja_, "他言語キーボード配列使用時も日本語配列で処理します",
            "Force Japanese layout even when another OS layout is selected"),
      &japanese_layout_toggle_);
  os_card_->AddToggleRow(
      LText(is_ja_, "ログイン時に変換エンジンを起動",
            "Start conversion engine on login"),
      LText(is_ja_, "macOS ログイン時に変換プロセスを先行起動します",
            "Prelaunch Mozenz engine automatically on login"),
      &startup_toggle_);
#elif defined(_WIN32)
  os_card_->AddToggleRow(
      LText(is_ja_, "カーソル付近に入力モードを表示",
            "Show input mode indicator near the cursor"),
      LText(is_ja_, "「あ」「A」などのモード表示をカーソル近くに表示します",
            "Display current input mode badge near the caret"),
      &mode_indicator_toggle_);
  os_card_->AddToggleRow(
      LText(is_ja_, "起動時に既定の IME か確認する",
            "Check if Mozenz is the default IME on startup"),
      LText(is_ja_, "ログイン時に既定IMEに設定されているかチェックします",
            "Prompt when Mozenz is not configured as the default IME"),
      &check_default_toggle_);
#else
  os_section_title_->setVisible(false);
  os_card_->setVisible(false);
#endif

  layout->addWidget(os_section_title_);
  layout->addWidget(os_card_);

  // Signals for Basics page
  QObject::connect(input_mode_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     edit_roman_table_button_->setEnabled(idx == 0 || idx == 2);
                     if (is_populating_ui_) return;
                     ApplyPreeditComboToProto(input_mode_combo_,
                                              &state_.proto_config);
                     MarkDirty();
                   });
  QObject::connect(edit_roman_table_button_, &QPushButton::clicked, this,
                   [this]() {
                     if (EditRomanTableInteractive(this, &state_.proto_config)) {
                       MarkDirty();
                     }
                   });
  QObject::connect(keymap_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_session_keymap(
                         static_cast<config::Config::SessionKeymap>(idx));
                     MarkDirty();
                   });
  QObject::connect(edit_keymap_button_, &QPushButton::clicked, this, [this]() {
    if (EditKeymapInteractive(this, &state_.proto_config)) {
      is_populating_ui_ = true;
      keymap_combo_->setCurrentIndex(
          static_cast<int>(state_.proto_config.session_keymap()));
      is_populating_ui_ = false;
      MarkDirty();
    }
  });
  QObject::connect(punctuation_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_punctuation_method(
                         static_cast<config::Config::PunctuationMethod>(idx));
                     MarkDirty();
                   });
  QObject::connect(symbol_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_symbol_method(
                         static_cast<config::Config::SymbolMethod>(idx));
                     MarkDirty();
                   });
  QObject::connect(space_form_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_space_character_form(
                         static_cast<config::Config::FundamentalCharacterForm>(
                             idx));
                     MarkDirty();
                   });
  QObject::connect(shift_mode_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_shift_key_mode_switch(
                         static_cast<config::Config::ShiftKeyModeSwitch>(idx));
                     MarkDirty();
                   });
  QObject::connect(
      shift_immediate_return_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        state_.root_gru_config.enable_shift_immediate_japanese_return = checked;
        MarkDirty();
      });

#ifdef __APPLE__
  QObject::connect(yen_sign_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_yen_sign_character(
                         static_cast<config::Config::YenSignCharacter>(idx));
                     MarkDirty();
                   });
  QObject::connect(japanese_layout_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_use_japanese_layout(checked);
                     MarkDirty();
                   });
  QObject::connect(startup_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.startup_enabled = checked;
                     MarkDirty();
                   });
#elif defined(_WIN32)
  QObject::connect(mode_indicator_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_use_mode_indicator(checked);
                     MarkDirty();
                   });
  QObject::connect(check_default_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_check_default(checked);
                     MarkDirty();
                   });
#endif

  return WrapInScrollPage(
      LText(is_ja_, "基本・入力", "Basics & Input"),
      LText(is_ja_, "文字の打ち方や記号・キー操作などの基本設定を行います。",
            "Configure typing style, punctuation, symbols, and keymap."),
      body);
}

QWidget* ConfigDialog::BuildAiLivePage() {
  auto* body = new QWidget();
  auto* layout = new QVBoxLayout(body);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setSpacing(10);

  // Section 1: 5-level Compute / Accuracy Balance Slider
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "AI 変換精度・計算量バランス",
            "AI Conversion Quality & Compute Balance"),
      body));
  auto* tier_card = new SettingCard(body);

  auto* tier_block = new QWidget();
  auto* tier_layout = new QVBoxLayout(tier_block);
  tier_layout->setContentsMargins(0, 0, 0, 0);
  tier_layout->setSpacing(10);

  auto* tier_header = new QHBoxLayout();
  tier_header->setContentsMargins(0, 0, 0, 0);
  tier_header->setSpacing(8);
  auto* tier_title = new QLabel(
      LText(is_ja_, "変換の精度と軽さのバランス", "Quality vs. Speed Level"),
      tier_block);
  tier_title->setObjectName(QStringLiteral("SettingTitle"));
  QFont ttf = tier_title->font();
  ttf.setWeight(QFont::DemiBold);
  tier_title->setFont(ttf);
  compute_tier_badge_ = CreateBadgeLabel(QString(), "neutral", tier_block);
  tier_header->addWidget(tier_title);
  tier_header->addWidget(compute_tier_badge_);
  tier_header->addStretch(1);
  tier_layout->addLayout(tier_header);

  compute_tier_slider_ = new QSlider(Qt::Horizontal, tier_block);
  compute_tier_slider_->setRange(1, 5);
  compute_tier_slider_->setSingleStep(1);
  compute_tier_slider_->setPageStep(1);
  compute_tier_slider_->setTickPosition(QSlider::TicksBelow);
  compute_tier_slider_->setTickInterval(1);
  tier_layout->addWidget(compute_tier_slider_);

  auto* ticks_row = new QHBoxLayout();
  ticks_row->setContentsMargins(0, 0, 0, 0);
  ticks_row->setSpacing(0);
  const char* kJaTicks[5] = {"1 超軽量", "2 軽量", "3 バランス", "4 高品質",
                             "5 高精度"};
  const char* kEnTicks[5] = {"1 Ultra Light", "2 Light", "3 Balanced",
                             "4 High Quality", "5 Max AI"};
  for (int i = 0; i < 5; ++i) {
    auto* btn = new QPushButton(LText(is_ja_, kJaTicks[i], kEnTicks[i]),
                                tier_block);
    btn->setObjectName(QStringLiteral("TierTickButton"));
    btn->setCursor(Qt::PointingHandCursor);
    btn->setProperty("activeTier", false);
    const int tier_val = i + 1;
    QObject::connect(btn, &QPushButton::clicked, this,
                     [this, tier_val]() { OnComputeTierChosen(tier_val); });
    tier_tick_buttons_[i] = btn;
    if (i > 0) {
      ticks_row->addStretch(1);
    }
    ticks_row->addWidget(btn);
  }
  tier_layout->addLayout(ticks_row);

  auto* summary_box = new QFrame(tier_block);
  summary_box->setObjectName(QStringLiteral("TierSummaryBox"));
  auto* summary_layout = new QVBoxLayout(summary_box);
  summary_layout->setContentsMargins(12, 10, 12, 10);
  summary_layout->setSpacing(4);
  compute_tier_summary_label_ = new QLabel(summary_box);
  compute_tier_summary_label_->setWordWrap(true);
  summary_layout->addWidget(compute_tier_summary_label_);
  model_status_label_ = new QLabel(summary_box);
  model_status_label_->setObjectName(QStringLiteral("MutedInfoLabel"));
  model_status_label_->setWordWrap(true);
  QFont msf = model_status_label_->font();
  msf.setPointSizeF(std::max(8.5, msf.pointSizeF() - 1.0));
  model_status_label_->setFont(msf);
  summary_layout->addWidget(model_status_label_);
  tier_layout->addWidget(summary_box);

  tier_card->AddWidgetBlock(tier_block, 14, 14);
  layout->addWidget(tier_card);

  QObject::connect(compute_tier_slider_, &QSlider::valueChanged, this,
                   [this](int val) {
                     if (is_populating_ui_) return;
                     OnComputeTierChosen(val);
                   });

  // Section 2: Live conversion
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "ライブ変換と表示", "Live Conversion & Display"), body));
  auto* live_card = new SettingCard(body);

  live_card->AddToggleRow(
      LText(is_ja_, "ライブ変換を有効にする", "Enable Live Conversion"),
      LText(is_ja_, "キー入力と同時に自動で漢字かな交じり文へ変換します",
            "Automatically convert reading into kanji/kana while typing"),
      &live_conversion_toggle_);

  live_card->AddToggleRow(
      LText(is_ja_, "長文を自動で確定していく",
            "Auto-commit earlier segments in long sentences"),
      LText(is_ja_,
            "一定の長さになると前の文節から順に自動確定し、長文入力を快適にします",
            "Automatically commit frozen leading segments as you keep typing"),
      &live_auto_commit_toggle_);

  live_card->AddToggleRow(
      LText(is_ja_, "通常変換時に文節区切り「/」を表示",
            "Show segment separator (/) during conversion"),
      LText(is_ja_, "スペースキー等での変換中に文節の切れ目を分かりやすく表示します",
            "Visually mark segment boundaries during Space conversion"),
      &separator_conversion_toggle_);

  live_card->AddToggleRow(
      LText(is_ja_, "ライブ変換時にも文節区切り「/」を表示",
            "Show segment separator (/) during Live Conversion"),
      LText(is_ja_, "入力中のライブ変換テキストにも文節の切れ目を表示します",
            "Visually mark segment boundaries while Live Conversion is active"),
      &separator_live_toggle_);

  layout->addWidget(live_card);

  QObject::connect(live_conversion_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.root_gru_config.enable_live_conversion = checked;
                     UpdateConditionalControlStates();
                     MarkDirty();
                   });
  QObject::connect(
      live_auto_commit_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        state_.root_gru_config.enable_live_conversion_auto_commit = checked;
        if (checked) {
          state_.root_gru_config.enable_live_conversion_prefix_freezing = true;
        }
        MarkDirty();
      });
  QObject::connect(
      separator_conversion_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        state_.root_gru_config.show_segment_separator_in_conversion = checked;
        MarkDirty();
      });
  QObject::connect(
      separator_live_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        state_.root_gru_config.show_segment_separator_in_live_conversion =
            checked;
        MarkDirty();
      });

  // Section 3: Automatic Typo Correction
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "タイプミス自動修正", "Automatic Typo Correction"), body));
  auto* typo_card = new SettingCard(body);

  typo_card->AddToggleRow(
      LText(is_ja_, "ローマ字打ち間違いを自動修正（変換時）",
            "Auto-correct Romaji typing mistakes on conversion"),
      LText(is_ja_,
            "未変換の子音残り（例: tnki→てんき）や隣接キー誤打鍵を変換候補に自動補正します",
            "Fix unconverted consonants (e.g. tnki -> てんき) and adjacent-key slips"),
      &typo_correction_toggle_);
  typo_correction_toggle_->setObjectName(QStringLiteral("TypoCorrectionToggle"));

  typo_card->AddToggleRow(
      LText(is_ja_, "ライブ変換中も明確な打鍵ミスを自動修正",
            "Auto-correct clear typos during Live Conversion"),
      LText(is_ja_,
            "未変換ASCII残りや同子音連打（tん・っっ等）をライブ変換中にも自動修正します（通常のひらがな文脈書き換えは行いません）",
            "Fix obvious structural typos (e.g. tん, っっ) while typing live; valid hiragana context is never rewritten"),
      &live_typo_correction_toggle_);
  live_typo_correction_toggle_->setObjectName(
      QStringLiteral("LiveTypoCorrectionToggle"));

  typo_card->AddToggleRow(
      LText(is_ja_, "文脈からひらがな誤打鍵も修正提案（Space変換）",
            "Suggest contextual hiragana typo fixes on Space conversion"),
      LText(is_ja_,
            "かなとして読める誤打鍵（例: かな漢字のへんきん→変換）を文脈スコアで候補に提示します（オンのまま意図しない修正が多い場合はオフにしてください）",
            "Suggest replacements for valid-looking hiragana typos using context (turn off if over-correcting)"),
      &typo_context_detection_toggle_);
  typo_context_detection_toggle_->setObjectName(
      QStringLiteral("TypoContextDetectionToggle"));

  layout->addWidget(typo_card);

  QObject::connect(typo_correction_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     MutableActiveProfile(&state_)->enable_typo_correction =
                         checked;
                     UpdateConditionalControlStates();
                     MarkDirty();
                   });
  QObject::connect(
      live_typo_correction_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        MutableActiveProfile(&state_)->enable_live_typo_correction = checked;
        MarkDirty();
      });
  QObject::connect(
      typo_context_detection_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        MutableActiveProfile(&state_)->enable_typo_context_detection =
            checked;
        MarkDirty();
      });

  // Section 4: English fallback & Suggestions
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "英語自動変換・入力予測",
            "English Auto-Fallback & Suggestions"),
      body));
  auto* assist_card = new SettingCard(body);

  assist_card->AddToggleRow(
      LText(is_ja_, "日本語モードのまま英単語を自動変換",
            "Automatically restore English words in Japanese mode"),
      LText(is_ja_, "ローマ字のまま打った英単語（例: mergesuru）を英単語へ復元します",
            "Detect English words typed in Romaji (e.g. mergesuru -> mergeする)"),
      &english_fallback_toggle_, &english_fallback_badge_);

  auto* words_block = new QWidget();
  auto* words_layout = new QVBoxLayout(words_block);
  words_layout->setContentsMargins(0, 0, 0, 0);
  words_layout->setSpacing(6);
  auto* words_title = new QLabel(
      LText(is_ja_, "よく使う英単語を追加（1行に1単語、またはカンマ区切り）",
            "Custom English words (one per line or comma-separated)"),
      words_block);
  words_title->setObjectName(QStringLiteral("SettingTitle"));
  QFont wtf = words_title->font();
  wtf.setWeight(QFont::DemiBold);
  words_title->setFont(wtf);
  user_english_words_edit_ = new QPlainTextEdit(words_block);
  user_english_words_edit_->setFixedHeight(74);
  user_english_words_edit_->setPlaceholderText(
      QStringLiteral("kubernetes, terraform, rebase"));
  words_layout->addWidget(words_title);
  words_layout->addWidget(user_english_words_edit_);
  assist_card->AddWidgetBlock(words_block, 10, 12);

  assist_card->AddToggleRow(
      LText(is_ja_, "入力予測（サジェスト）を表示",
            "Show predictive suggestions while typing"),
      LText(is_ja_, "入力履歴や辞書から変換候補の先読みを表示します",
            "Show candidate suggestions from history and dictionaries"),
      &suggest_toggle_, &suggest_badge_);

  suggestions_size_spin_ = new QSpinBox();
  suggestions_size_spin_->setRange(1, 9);
  assist_card->AddControlRow(
      LText(is_ja_, "入力予測の最大候補数", "Maximum suggestions"),
      LText(is_ja_, "サジェストウィンドウに表示する最大件数（1〜9）",
            "Maximum number of suggestion candidates (1-9)"),
      suggestions_size_spin_);

  layout->addWidget(assist_card);

  QObject::connect(english_fallback_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     ApplyEnglishFallbackEnabled(checked, &state_.root_gru_config,
                                                 MutableActiveProfile(&state_));
                     UpdateBundledBadgeAndToggle(
                         english_fallback_toggle_, english_fallback_badge_,
                         GetEnglishFallbackState(state_.root_gru_config,
                                                 ActiveProfile(state_)),
                         is_ja_);
                     UpdateConditionalControlStates();
                     MarkDirty();
                   });
  QObject::connect(
      user_english_words_edit_, &QPlainTextEdit::textChanged, this, [this]() {
        if (is_populating_ui_) return;
        MutableActiveProfile(&state_)->user_english_words =
            ParseUserEnglishWords(
                user_english_words_edit_->toPlainText().toStdString());
        MarkDirty();
      });
  QObject::connect(suggest_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     ApplySuggestEnabled(checked, &state_.proto_config);
                     UpdateBundledBadgeAndToggle(
                         suggest_toggle_, suggest_badge_,
                         GetSuggestState(state_.proto_config), is_ja_);
                     UpdateConditionalControlStates();
                     MarkDirty();
                   });
  QObject::connect(suggestions_size_spin_,
                   QOverload<int>::of(&QSpinBox::valueChanged), this,
                   [this](int val) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_suggestions_size(
                         static_cast<uint32_t>(val));
                     MarkDirty();
                   });

  return WrapInScrollPage(
      LText(is_ja_, "AI・ライブ変換", "AI & Live Conversion"),
      LText(is_ja_,
            "変換精度と動作の軽さのバランスや、ライブ変換・英語補完を調整します。",
            "Tune AI quality vs. speed balance, Live Conversion, and English fallback."),
      body);
}

QWidget* ConfigDialog::BuildProfilesPage() {
  auto* body = new QWidget();
  auto* layout = new QVBoxLayout(body);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setSpacing(10);

  // Section 1: Active profile
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "コンテキストプロファイル", "Context Profile"), body));
  auto* prof_card = new SettingCard(body);

  auto* prof_ctrl = new QWidget();
  auto* prof_row = new QHBoxLayout(prof_ctrl);
  prof_row->setContentsMargins(0, 0, 0, 0);
  prof_row->setSpacing(6);
  profile_combo_ = new QComboBox();
  profile_combo_->setMinimumWidth(185);
  add_profile_button_ = new QPushButton(LText(is_ja_, "追加...", "Add..."));
  delete_profile_button_ = new QPushButton(LText(is_ja_, "削除", "Delete"));
  prof_row->addWidget(profile_combo_);
  prof_row->addWidget(add_profile_button_);
  prof_row->addWidget(delete_profile_button_);

  prof_card->AddControlRow(
      LText(is_ja_, "現在のプロファイル", "Active profile"),
      LText(is_ja_, "用途に合わせて変換傾向や学習データを切り替えます",
            "Switch conversion tuning and isolated personalization by context"),
      prof_ctrl);

  auto* desc_box = new QFrame();
  desc_box->setObjectName(QStringLiteral("TierSummaryBox"));
  auto* desc_layout = new QVBoxLayout(desc_box);
  desc_layout->setContentsMargins(12, 10, 12, 10);
  desc_layout->setSpacing(4);
  profile_desc_label_ = new QLabel(desc_box);
  profile_desc_label_->setWordWrap(true);
  auto* tip_label = new QLabel(
      LText(is_ja_,
            "ヒント: 入力中に「ぷろふぁいる」と変換すると、ウィンドウ単位で即座に切り替えられます。",
            "Tip: Type 'profile' and convert to switch profiles inline without opening settings."),
      desc_box);
  tip_label->setObjectName(QStringLiteral("MutedInfoLabel"));
  tip_label->setWordWrap(true);
  QFont tlf = tip_label->font();
  tlf.setPointSizeF(std::max(8.5, tlf.pointSizeF() - 1.0));
  tip_label->setFont(tlf);
  desc_layout->addWidget(profile_desc_label_);
  desc_layout->addWidget(tip_label);
  prof_card->AddWidgetBlock(desc_box, 10, 12);

  layout->addWidget(prof_card);

  QObject::connect(profile_combo_,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   [this](int idx) {
                     if (is_populating_ui_ || idx < 0) return;
                     const std::string chosen =
                         profile_combo_->itemData(idx).toString().toStdString();
                     if (chosen == state_.current_profile) return;
                     if (state_.working_profiles.find(chosen) ==
                         state_.working_profiles.end()) {
                       state_.working_profiles[chosen] =
                           config::GruConfigManager::GetEffectiveProfileConfig(
                               state_.root_gru_config, chosen);
                     }
                     state_.current_profile = chosen;
                     PopulateProfileRelatedUi();
                     MarkDirty();
                   });
  QObject::connect(add_profile_button_, &QPushButton::clicked, this, [this]() {
    if (!AddProfileInteractive(this, &state_)) {
      return;
    }
    PopulateProfileRelatedUi();
    RebuildAppProfileTable();
    MarkDirty();
  });
  QObject::connect(delete_profile_button_, &QPushButton::clicked, this, [this]() {
    const int idx = profile_combo_->currentIndex();
    if (idx < 0) return;
    const std::string target =
        profile_combo_->itemData(idx).toString().toStdString();
    if (!DeleteProfileInteractive(this, target, &state_)) {
      return;
    }
    PopulateProfileRelatedUi();
    RebuildAppProfileTable();
    MarkDirty();
  });

  // Section 2: App-linked automatic switching
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "アプリ別自動切り替え", "App-Based Automatic Switching"),
      body));
  auto* app_card = new SettingCard(body);

  app_card->AddToggleRow(
      LText(is_ja_, "使用中のアプリに応じてプロファイルを自動切替",
            "Automatically switch profile by active application"),
      LText(is_ja_,
            "エディタ・チャットなど登録したアプリへ切り替えると自動でプロファイルを変更します",
            "Switch automatically when focusing registered apps (e.g. code, slack)"),
      &app_profile_switch_toggle_);

  auto* table_block = new QWidget();
  auto* table_layout = new QVBoxLayout(table_block);
  table_layout->setContentsMargins(0, 0, 0, 0);
  table_layout->setSpacing(8);

  app_profile_table_ = new QTableWidget(0, 2, table_block);
  app_profile_table_->setHorizontalHeaderLabels(QStringList{
      LText(is_ja_, "アプリ名 (例: code, slack)", "Application (e.g. code)"),
      LText(is_ja_, "適用プロファイル", "Target Profile"),
  });
  app_profile_table_->horizontalHeader()->setSectionResizeMode(
      0, QHeaderView::Stretch);
  app_profile_table_->horizontalHeader()->setSectionResizeMode(
      1, QHeaderView::Stretch);
  app_profile_table_->verticalHeader()->setVisible(false);
  app_profile_table_->setSelectionBehavior(QAbstractItemView::SelectRows);
  app_profile_table_->setSelectionMode(QAbstractItemView::SingleSelection);
  app_profile_table_->setMinimumHeight(150);
  app_profile_table_->setMaximumHeight(220);
  table_layout->addWidget(app_profile_table_);

  auto* table_btn_row = new QHBoxLayout();
  table_btn_row->setContentsMargins(0, 0, 0, 0);
  table_btn_row->setSpacing(8);
  add_app_rule_button_ =
      new QPushButton(LText(is_ja_, "+ ルールを追加", "+ Add Rule"), table_block);
  remove_app_rule_button_ = new QPushButton(
      LText(is_ja_, "- 選択行を削除", "- Remove Selected"), table_block);
  table_btn_row->addWidget(add_app_rule_button_);
  table_btn_row->addWidget(remove_app_rule_button_);
  table_btn_row->addStretch(1);
  table_layout->addLayout(table_btn_row);

  app_card->AddWidgetBlock(table_block, 12, 12);
  layout->addWidget(app_card);

  QObject::connect(
      app_profile_switch_toggle_, &ToggleSwitch::toggled, this,
      [this](bool checked) {
        if (is_populating_ui_) return;
        state_.root_gru_config.enable_app_profile_switching = checked;
        UpdateConditionalControlStates();
        MarkDirty();
      });
  QObject::connect(app_profile_table_, &QTableWidget::itemChanged, this,
                   [this](QTableWidgetItem*) {
                     if (is_populating_ui_) return;
                     SyncAppProfileTableToState();
                     MarkDirty();
                   });
  QObject::connect(add_app_rule_button_, &QPushButton::clicked, this, [this]() {
    is_populating_ui_ = true;
    const int row = app_profile_table_->rowCount();
    app_profile_table_->insertRow(row);
    auto* app_item = new QTableWidgetItem(QString());
    app_profile_table_->setItem(row, 0, app_item);

    auto* combo = new QComboBox(app_profile_table_);
    PopulateProfileComboDefaultFirst(combo, state_.working_profiles, is_ja_);
    int def_idx =
        combo->findData(QString::fromUtf8(state_.current_profile.c_str()));
    if (def_idx < 0) {
      def_idx = combo->findData(QStringLiteral("default"));
    }
    combo->setCurrentIndex(def_idx >= 0 ? def_idx : 0);
    QObject::connect(combo,
                     QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                     [this](int) {
                       if (is_populating_ui_) return;
                       SyncAppProfileTableToState();
                       MarkDirty();
                     });
    app_profile_table_->setCellWidget(row, 1, combo);
    is_populating_ui_ = false;
    app_profile_table_->setCurrentCell(row, 0);
    app_profile_table_->editItem(app_item);
  });
  QObject::connect(
      remove_app_rule_button_, &QPushButton::clicked, this, [this]() {
        const int row = app_profile_table_->currentRow();
        if (row < 0) return;
        is_populating_ui_ = true;
        app_profile_table_->removeRow(row);
        is_populating_ui_ = false;
        SyncAppProfileTableToState();
        MarkDirty();
      });

  return WrapInScrollPage(
      LText(is_ja_, "プロファイル", "Profiles"),
      LText(is_ja_, "用途ごとの設定プロファイルと、アプリに応じた自動切り替えを管理します。",
            "Manage context profiles and per-application auto-switching rules."),
      body);
}

QWidget* ConfigDialog::BuildDictionaryLearningPage() {
  auto* body = new QWidget();
  auto* layout = new QVBoxLayout(body);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setSpacing(10);

  // Section 1: Dictionary
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "ユーザー辞書・単語登録", "User Dictionary & Word Registration"),
      body));
  auto* dict_card = new SettingCard(body);

  edit_user_dict_button_ =
      new QPushButton(LText(is_ja_, "辞書ツールを開く...", "Edit Dictionary..."));
  dict_card->AddControlRow(
      LText(is_ja_, "ユーザー辞書を編集", "Edit user dictionary"),
      LText(is_ja_, "登録済み単語の一覧管理やインポートを行います",
            "Manage custom words, readings, and dictionary imports"),
      edit_user_dict_button_);

  word_register_button_ =
      new QPushButton(LText(is_ja_, "単語を登録...", "Register Word..."));
  dict_card->AddControlRow(
      LText(is_ja_, "単語をすぐに登録", "Quick word registration"),
      LText(is_ja_, "新しい読みと変換候補を1件すぐ追加できます",
            "Quickly add a new word and reading to your user dictionary"),
      word_register_button_);

  layout->addWidget(dict_card);

  QObject::connect(edit_user_dict_button_, &QPushButton::clicked, this,
                   [this]() {
                     if (client_ != nullptr) {
                       client_->LaunchTool("dictionary_tool", "");
                     }
                   });
  QObject::connect(word_register_button_, &QPushButton::clicked, this,
                   [this]() {
                     if (client_ != nullptr) {
                       client_->LaunchTool("word_register_dialog", "");
                     }
                   });

  // Section 2: Learning & Privacy
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "学習とプライバシー", "Learning & Privacy"), body));
  auto* learn_card = new SettingCard(body);

  learn_card->AddToggleRow(
      LText(is_ja_, "入力内容から変換を学習する",
            "Learn from your conversions"),
      LText(is_ja_,
            "確定した変換結果から入力履歴と AI モデル（GRU / Zenzai）を自動で賢くします",
            "Adapt history and neural models (GRU & Zenzai) from your commits"),
      &learning_toggle_, &learning_badge_);

  learn_card->AddToggleRow(
      LText(is_ja_, "インスタント速習モード（1回ですぐ覚える）",
            "Instant learning mode (1-shot adaptation)"),
      LText(is_ja_,
            "1回確定しただけで次回から最上位候補に出やすくします（現プロファイル別設定）",
            "Strongly boost committed conversions on the very next input"),
      &instant_mode_toggle_);

  learn_card->AddToggleRow(
      LText(is_ja_, "シークレットモード（一時停止）",
            "Secret mode (pause personalization)"),
      LText(is_ja_,
            "履歴学習・予測サジェスト・ユーザー辞書の参照を一時的に無効にします",
            "Temporarily disable learning, history suggestions, and user dictionary"),
      &incognito_mode_toggle_);

  clear_learning_button_ = new QPushButton(
      LText(is_ja_, "リセット...", "Reset..."));
  clear_learning_button_->setObjectName(QStringLiteral("DangerButton"));
  learn_card->AddControlRow(
      LText(is_ja_, "学習データをリセット", "Reset personalization data"),
      LText(is_ja_,
            "選択中プロファイルの変換履歴と AI 個人学習データを初期化します",
            "Clear input history and learned neural data for the active profile"),
      clear_learning_button_);

  layout->addWidget(learn_card);

  QObject::connect(learning_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     ApplyLearningEnabled(checked, &state_.proto_config,
                                          MutableActiveProfile(&state_));
                     UpdateBundledBadgeAndToggle(
                         learning_toggle_, learning_badge_,
                         GetLearningState(state_.proto_config,
                                          ActiveProfile(state_)),
                         is_ja_);
                     MarkDirty();
                   });
  QObject::connect(instant_mode_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     MutableActiveProfile(&state_)->enable_instant_mode =
                         checked;
                     MarkDirty();
                   });
  QObject::connect(incognito_mode_toggle_, &ToggleSwitch::toggled, this,
                   [this](bool checked) {
                     if (is_populating_ui_) return;
                     state_.proto_config.set_incognito_mode(checked);
                     MarkDirty();
                   });
  QObject::connect(clear_learning_button_, &QPushButton::clicked, this,
                   [this]() {
                     ClearPersonalizationDataInteractive(this, client_.get(),
                                                         state_);
                   });

  // Section 3: Conversion Statistics Summary
  layout->addWidget(CreateSectionTitleLabel(
      LText(is_ja_, "変換正確率サマリー", "Conversion Accuracy Summary"), body));
  auto* stats_card = new SettingCard(body);

  auto* stats_block = new QWidget();
  auto* stats_layout = new QVBoxLayout(stats_block);
  stats_layout->setContentsMargins(0, 0, 0, 0);
  stats_layout->setSpacing(8);

  auto* grid = new QGridLayout();
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setHorizontalSpacing(14);
  grid->setVerticalSpacing(6);

  auto make_key = [stats_block](const QString& text) {
    auto* lbl = new QLabel(text, stats_block);
    lbl->setObjectName(QStringLiteral("MutedInfoLabel"));
    return lbl;
  };
  auto make_val = [stats_block]() {
    auto* lbl = new QLabel(stats_block);
    lbl->setWordWrap(true);
    lbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
    QFont vf = lbl->font();
    vf.setWeight(QFont::DemiBold);
    lbl->setFont(vf);
    return lbl;
  };

  stats_live_value_ = make_val();
  stats_space_value_ = make_val();
  stats_overall_value_ = make_val();
  stats_neural_value_ = make_val();

  grid->addWidget(make_key(LText(is_ja_, "ライブ変換 正確率:",
                                 "Live Conversion:")),
                  0, 0);
  grid->addWidget(stats_live_value_, 0, 1);
  grid->addWidget(make_key(LText(is_ja_, "Space 変換 Top-1:",
                                 "Space Top-1:")),
                  1, 0);
  grid->addWidget(stats_space_value_, 1, 1);
  grid->addWidget(make_key(LText(is_ja_, "総確定数 / 文字数:",
                                 "Total Commits:")),
                  2, 0);
  grid->addWidget(stats_overall_value_, 2, 1);
  grid->addWidget(make_key(LText(is_ja_, "AI 稼働実績:",
                                 "Engine Usage:")),
                  3, 0);
  grid->addWidget(stats_neural_value_, 3, 1);
  grid->setColumnStretch(1, 1);
  stats_layout->addLayout(grid);

  auto* stats_btn_row = new QHBoxLayout();
  stats_btn_row->setContentsMargins(0, 4, 0, 0);
  stats_btn_row->setSpacing(8);
  stats_btn_row->addStretch(1);
  refresh_stats_button_ =
      new QPushButton(LText(is_ja_, "最新に更新", "Refresh"), stats_block);
  reset_stats_button_ =
      new QPushButton(LText(is_ja_, "統計をリセット", "Reset Stats"), stats_block);
  stats_btn_row->addWidget(refresh_stats_button_);
  stats_btn_row->addWidget(reset_stats_button_);
  stats_layout->addLayout(stats_btn_row);

  stats_card->AddWidgetBlock(stats_block, 12, 12);
  layout->addWidget(stats_card);

  QObject::connect(refresh_stats_button_, &QPushButton::clicked, this,
                   &ConfigDialog::RefreshStatsSummary);
  QObject::connect(reset_stats_button_, &QPushButton::clicked, this, [this]() {
    const QString prompt = LText(
        is_ja_, "変換正確率の統計を初期化（リセット）しますか？",
        "Are you sure you want to reset conversion accuracy statistics?");
    if (QMessageBox::Ok !=
        QMessageBox::question(this, windowTitle(), prompt,
                              QMessageBox::Ok | QMessageBox::Cancel,
                              QMessageBox::Cancel)) {
      return;
    }
    config::ConversionStatsManager::ResetStats();
    RefreshStatsSummary();
  });

  return WrapInScrollPage(
      LText(is_ja_, "辞書・学習", "Dictionary & Learning"),
      LText(is_ja_, "ユーザー辞書の管理や AI 学習の挙動、変換正確率を確認できます。",
            "Manage user dictionary, AI learning, privacy mode, and accuracy stats."),
      body);
}

void ConfigDialog::ReloadFromDisk() {
  if (!ReloadAllStateFromDisk(client_.get(), &state_)) {
    QMessageBox::critical(this, windowTitle(),
                          tr("Failed to get current config values."));
  }
  PopulateAllUiFromState();
  if (QPushButton* apply_btn = button_box_->button(QDialogButtonBox::Apply)) {
    apply_btn->setEnabled(false);
  }
  has_unapplied_edits_ = false;
}

void ConfigDialog::PopulateAllUiFromState() {
  is_populating_ui_ = true;

  SetPreeditComboFromProto(state_.proto_config, input_mode_combo_);
  edit_roman_table_button_->setEnabled(
      input_mode_combo_->currentIndex() == 0 ||
      input_mode_combo_->currentIndex() == 2);
  keymap_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.session_keymap()));
  punctuation_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.punctuation_method()));
  symbol_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.symbol_method()));
  space_form_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.space_character_form()));
  shift_mode_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.shift_key_mode_switch()));
  shift_immediate_return_toggle_->SetCheckedImmediate(
      state_.root_gru_config.enable_shift_immediate_japanese_return);

#ifdef __APPLE__
  yen_sign_combo_->setCurrentIndex(
      static_cast<int>(state_.proto_config.yen_sign_character()));
  japanese_layout_toggle_->SetCheckedImmediate(
      state_.proto_config.use_japanese_layout());
  startup_toggle_->SetCheckedImmediate(state_.startup_enabled);
#elif defined(_WIN32)
  mode_indicator_toggle_->SetCheckedImmediate(
      state_.proto_config.use_mode_indicator());
  check_default_toggle_->SetCheckedImmediate(
      state_.proto_config.check_default());
#endif

  // Live conversion & display
  live_conversion_toggle_->SetCheckedImmediate(
      state_.root_gru_config.enable_live_conversion);
  live_auto_commit_toggle_->SetCheckedImmediate(
      state_.root_gru_config.enable_live_conversion_auto_commit);
  separator_conversion_toggle_->SetCheckedImmediate(
      state_.root_gru_config.show_segment_separator_in_conversion);
  separator_live_toggle_->SetCheckedImmediate(
      state_.root_gru_config.show_segment_separator_in_live_conversion);

  // Suggest & incognito
  UpdateBundledBadgeAndToggle(suggest_toggle_, suggest_badge_,
                              GetSuggestState(state_.proto_config), is_ja_);
  suggestions_size_spin_->setValue(
      std::clamp<int>(state_.proto_config.suggestions_size(), 1, 9));
  incognito_mode_toggle_->SetCheckedImmediate(
      state_.proto_config.incognito_mode());

  // App profile switching
  app_profile_switch_toggle_->SetCheckedImmediate(
      state_.root_gru_config.enable_app_profile_switching);

  is_populating_ui_ = false;

  RefreshModelAvailabilityStatus();
  PopulateProfileRelatedUi();
  RebuildAppProfileTable();
  RefreshStatsSummary();
}

void ConfigDialog::PopulateProfileRelatedUi() {
  is_populating_ui_ = true;

  PopulateProfileComboDefaultFirst(profile_combo_, state_.working_profiles,
                                   is_ja_);
  int selected_idx =
      profile_combo_->findData(QString::fromUtf8(state_.current_profile.c_str()));
  if (selected_idx < 0) {
    selected_idx = profile_combo_->findData(QStringLiteral("default"));
  }
  profile_combo_->setCurrentIndex(selected_idx >= 0 ? selected_idx : 0);
  delete_profile_button_->setEnabled(state_.current_profile != "default");

  profile_desc_label_->setText(QString::fromUtf8(
      GetProfileDescription(state_.current_profile, is_ja_).c_str()));

  const GruPenaltyConfig& prof = ActiveProfile(state_);
  const ComputeTier tier =
      DetectComputeTier(state_.root_gru_config, prof, model_avail_);
  UpdateComputeTierDisplay(tier);

  typo_correction_toggle_->SetCheckedImmediate(prof.enable_typo_correction);
  live_typo_correction_toggle_->SetCheckedImmediate(
      prof.enable_live_typo_correction);
  typo_context_detection_toggle_->SetCheckedImmediate(
      prof.enable_typo_context_detection);

  UpdateBundledBadgeAndToggle(
      english_fallback_toggle_, english_fallback_badge_,
      GetEnglishFallbackState(state_.root_gru_config, prof), is_ja_);
  user_english_words_edit_->setPlainText(
      QString::fromUtf8(FormatUserEnglishWords(prof.user_english_words).c_str()));

  UpdateBundledBadgeAndToggle(
      learning_toggle_, learning_badge_,
      GetLearningState(state_.proto_config, prof), is_ja_);
  instant_mode_toggle_->SetCheckedImmediate(prof.enable_instant_mode);

  is_populating_ui_ = false;
  UpdateConditionalControlStates();
}

void ConfigDialog::UpdateComputeTierDisplay(ComputeTier tier) {
  const bool was_populating = is_populating_ui_;
  is_populating_ui_ = true;

  const int slider_val =
      (tier == ComputeTier::kCustom) ? 3 : static_cast<int>(tier);
  compute_tier_slider_->setValue(slider_val);

  for (int i = 0; i < 5; ++i) {
    const bool active =
        (tier != ComputeTier::kCustom) && (static_cast<int>(tier) == (i + 1));
    if (tier_tick_buttons_[i]->property("activeTier").toBool() != active) {
      tier_tick_buttons_[i]->setProperty("activeTier", active);
      tier_tick_buttons_[i]->style()->unpolish(tier_tick_buttons_[i]);
      tier_tick_buttons_[i]->style()->polish(tier_tick_buttons_[i]);
    }
  }

  QString badge_text;
  const char* badge_tone = "neutral";
  QString summary_text;

  switch (tier) {
    case ComputeTier::kUltraLight:
      badge_text = LText(is_ja_, "段階 1: 超軽量・省電力", "Level 1: Ultra Light");
      summary_text = LText(
          is_ja_,
          "軽量 GRU モデル（grumodel.bin）のみで高速変換（Zenzai 未使用・ライブ固定 12文字）。省電力や低スペック PC に最適です。",
          "Uses only lightweight GRU (grumodel.bin, live freeze at 12 chars). Fastest response and lowest power usage.");
      break;
    case ComputeTier::kLight:
      badge_text = LText(is_ja_, "段階 2: 軽量", "Level 2: Light");
      summary_text = model_avail_.has_xsmall_zenzai
                         ? LText(is_ja_,
                                 "ハイブリッド自動切替 + 軽量 Zenzai (xsmall) + 軽量 GRU（ライブ固定 16文字）。負荷を抑えつつ AI 変換を活用します。",
                                 "Hybrid auto mode + Zenzai xsmall + lightweight GRU (live freeze at 16 chars).")
                         : LText(is_ja_,
                                 "ハイブリッド自動切替 + Zenzai (標準モデル) + 軽量 GRU（ライブ固定 16文字）。負荷を抑えつつ AI 変換を活用します。",
                                 "Hybrid auto mode + default Zenzai + lightweight GRU (live freeze at 16 chars).");
      break;
    case ComputeTier::kBalanced:
      badge_text = LText(is_ja_, "段階 3: バランス (推奨)",
                         "Level 3: Balanced (Recommended)");
      badge_tone = "success";
      summary_text = LText(
          is_ja_,
          "ハイブリッド自動切替 + 高精度 Zenzai (small) + 軽量 GRU（ライブ固定 20文字）。通常利用で精度と快適さを両立します。",
          "Hybrid auto mode + Zenzai small + lightweight GRU (live freeze at 20 chars). Recommended for everyday use.");
      break;
    case ComputeTier::kHighQuality:
      badge_text = LText(is_ja_, "段階 4: 高品質", "Level 4: High Quality");
      summary_text = model_avail_.has_new_gru
                         ? LText(is_ja_,
                                 "ハイブリッド自動切替 + 高精度 Zenzai (small) + 高精度 GRU (grumodel_new.bin・ライブ固定 24文字)。文脈の一貫性を重視します。",
                                 "Hybrid auto mode + Zenzai small + high-precision GRU (grumodel_new.bin, live freeze at 24 chars).")
                         : LText(is_ja_,
                                 "ハイブリッド自動切替 + 高精度 Zenzai (small) + 標準 GRU（ライブ固定 24文字）。文脈の一貫性を重視します。",
                                 "Hybrid auto mode + Zenzai small + standard GRU (live freeze at 24 chars).");
      break;
    case ComputeTier::kMaxAccuracy:
      badge_text = LText(is_ja_, "段階 5: 高精度・AIフル活用",
                         "Level 5: Max Accuracy");
      summary_text = model_avail_.has_new_gru
                         ? LText(is_ja_,
                                 "ライブ変換中も常に Zenzai (small) を優先し、高精度 GRU と広い探索幅を使用します（ライブ固定 28文字・GPU 環境推奨）。",
                                 "Always prioritizes Zenzai small even during Live Conversion with high-precision GRU (live freeze at 28 chars, GPU recommended).")
                         : LText(is_ja_,
                                 "ライブ変換中も常に Zenzai (small) を優先し、広い探索幅を使用します（ライブ固定 28文字・GPU 環境推奨）。",
                                 "Always prioritizes Zenzai small even during Live Conversion with wider candidate search (live freeze at 28 chars, GPU recommended).");
      break;
    case ComputeTier::kCustom:
      badge_text = LText(is_ja_, "カスタム", "Custom");
      badge_tone = "warning";
      summary_text = LText(
          is_ja_,
          "詳細設定で個別に調整されたパラメータが適用されています（スライダーや段階名を押すと選択段階へ一括切替します）。",
          "Parameters were customized in Advanced Settings (moving the slider switches to that preset).");
      break;
  }

  compute_tier_badge_->setText(badge_text);
  SetBadgeTone(compute_tier_badge_, badge_tone);
  compute_tier_badge_->setVisible(true);
  compute_tier_summary_label_->setText(summary_text);

  is_populating_ui_ = was_populating;
}

void ConfigDialog::OnComputeTierChosen(int tier_value) {
  const int clamped = std::clamp(tier_value, 1, 5);
  const ComputeTier tier = static_cast<ComputeTier>(clamped);
  const ComputeTierSpec spec = GetComputeTierSpec(tier);
  ApplyComputeTier(tier, model_avail_, &state_.root_gru_config,
                   MutableActiveProfile(&state_));
  for (auto& kv : state_.working_profiles) {
    kv.second.neural_engine_mode = spec.neural_engine_mode;
    kv.second.zenzai_max_rerank_candidates = spec.zenzai_max_rerank_candidates;
    kv.second.zenzai_max_beam_candidates = spec.zenzai_max_beam_candidates;
  }
  UpdateComputeTierDisplay(tier);
  MarkDirty();
}

void ConfigDialog::UpdateConditionalControlStates() {
  const bool live_on = live_conversion_toggle_->isChecked();
  live_auto_commit_toggle_->setEnabled(live_on);
  separator_live_toggle_->setEnabled(live_on);

  const bool typo_on = typo_correction_toggle_->isChecked();
  live_typo_correction_toggle_->setEnabled(typo_on && live_on);
  typo_context_detection_toggle_->setEnabled(typo_on);

  const bool en_on =
      GetEnglishFallbackState(state_.root_gru_config, ActiveProfile(state_)) !=
      BundledSettingState::kOff;
  user_english_words_edit_->setEnabled(en_on);

  const bool suggest_on =
      GetSuggestState(state_.proto_config) != BundledSettingState::kOff;
  suggestions_size_spin_->setEnabled(suggest_on);

  const bool app_switch_on = app_profile_switch_toggle_->isChecked();
  app_profile_table_->setEnabled(app_switch_on);
  add_app_rule_button_->setEnabled(app_switch_on);
  remove_app_rule_button_->setEnabled(app_switch_on);
}

void ConfigDialog::RefreshModelAvailabilityStatus() {
  model_avail_ = DetectLocalComputeTierModelAvailability();
  QString zenz_status;
  if (model_avail_.has_small_zenzai && model_avail_.has_xsmall_zenzai) {
    zenz_status = LText(is_ja_, "✓ Zenzai AI モデル: small / xsmall 検出済み",
                        "✓ Zenzai AI: small & xsmall ready");
  } else if (model_avail_.has_small_zenzai || model_avail_.has_xsmall_zenzai) {
    zenz_status =
        LText(is_ja_,
              model_avail_.has_small_zenzai
                  ? "✓ Zenzai AI モデル: small 検出済み"
                  : "✓ Zenzai AI モデル: xsmall 検出済み",
              model_avail_.has_small_zenzai
                  ? "✓ Zenzai AI: small ready"
                  : "✓ Zenzai AI: xsmall ready");
  } else {
    zenz_status = LText(is_ja_,
                        "⚠ Zenzai モデル (*.gguf) 未検出のため GRU モードで動作",
                        "⚠ No Zenzai GGUF model found (falling back to GRU)");
  }
  const QString gru_status = LText(
      is_ja_,
      model_avail_.has_new_gru
          ? "高精度 GRU (grumodel_new.bin) 利用可能"
          : "標準 GRU (grumodel.bin) で動作",
      model_avail_.has_new_gru
          ? "High-precision GRU (grumodel_new.bin) ready"
          : "Standard GRU (grumodel.bin) active");
  model_status_label_->setText(
      QStringLiteral("%1  |  %2").arg(zenz_status, gru_status));
}

void ConfigDialog::RefreshStatsSummary() {
  const FormattedConversionStats stats = LoadFormattedConversionStats(is_ja_);
  stats_live_value_->setText(stats.live_text);
  stats_space_value_->setText(stats.space_text);
  stats_overall_value_->setText(stats.overall_text);
  stats_neural_value_->setText(stats.neural_text);
}

void ConfigDialog::RebuildAppProfileTable() {
  is_populating_ui_ = true;
  app_profile_table_->setRowCount(0);

  const std::vector<AppProfileEntry> entries =
      ParseAppProfileMap(state_.root_gru_config.app_profile_map);
  for (int row = 0; row < static_cast<int>(entries.size()); ++row) {
    app_profile_table_->insertRow(row);
    auto* app_item = new QTableWidgetItem(
        QString::fromUtf8(entries[row].app_name.c_str()));
    app_profile_table_->setItem(row, 0, app_item);

    auto* combo = new QComboBox(app_profile_table_);
    PopulateProfileComboDefaultFirst(combo, state_.working_profiles, is_ja_);
    int idx = combo->findData(
        QString::fromUtf8(entries[row].profile_name.c_str()));
    if (idx < 0) {
      idx = combo->findData(QStringLiteral("default"));
    }
    combo->setCurrentIndex(idx >= 0 ? idx : 0);
    QObject::connect(combo,
                     QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                     [this](int) {
                       if (is_populating_ui_) return;
                       SyncAppProfileTableToState();
                       MarkDirty();
                     });
    app_profile_table_->setCellWidget(row, 1, combo);
  }
  is_populating_ui_ = false;
}

void ConfigDialog::SyncAppProfileTableToState() {
  std::vector<AppProfileEntry> entries;
  const int rows = app_profile_table_->rowCount();
  entries.reserve(rows);
  for (int r = 0; r < rows; ++r) {
    QTableWidgetItem* app_item = app_profile_table_->item(r, 0);
    auto* combo = qobject_cast<QComboBox*>(app_profile_table_->cellWidget(r, 1));
    if (app_item == nullptr || combo == nullptr) continue;
    const std::string app_name = app_item->text().trimmed().toStdString();
    const std::string prof_name = combo->currentData().toString().toStdString();
    if (!app_name.empty() && !prof_name.empty()) {
      entries.push_back({app_name, prof_name});
    }
  }
  state_.root_gru_config.app_profile_map = SerializeAppProfileMap(entries);
}

void ConfigDialog::MarkDirty() {
  if (is_populating_ui_) return;
  has_unapplied_edits_ = true;
  if (QPushButton* apply_btn = button_box_->button(QDialogButtonBox::Apply)) {
    apply_btn->setEnabled(true);
  }
}

bool ConfigDialog::SaveAll() {
  SyncAppProfileTableToState();
  if (!PersistConfigDialogState(this, client_.get(), &state_)) {
    return false;
  }
  has_unapplied_edits_ = false;
  if (QPushButton* apply_btn = button_box_->button(QDialogButtonBox::Apply)) {
    apply_btn->setEnabled(false);
  }
  return true;
}

void ConfigDialog::OnButtonBoxClicked(QAbstractButton* button) {
  switch (button_box_->buttonRole(button)) {
    case QDialogButtonBox::AcceptRole:
      if (SaveAll()) {
        close();
      }
      break;
    case QDialogButtonBox::ApplyRole:
      SaveAll();
      break;
    case QDialogButtonBox::RejectRole:
      close();
      break;
    default:
      break;
  }
}

void ConfigDialog::OnResetToDefaults() {
  const QString message = LText(
      is_ja_,
      "設定を初期値に戻しますか？\n"
      "※ユーザー辞書・個人学習データ・変換統計は消去されません。",
      "Do you want to reset all settings to their defaults?\n"
      "* User dictionary, personalization data, and statistics are preserved.");
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), message,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }
  ResetStateToDefaults(&state_, model_avail_);
  PopulateAllUiFromState();
  MarkDirty();
}

void ConfigDialog::OnOpenAdvancedSettings() {
  if (config_watch_timer_ != nullptr) {
    config_watch_timer_->stop();
  }
  SyncAppProfileTableToState();
  state_.disk_artifacts_modified = false;

  AdvancedConfigDialog adv(&state_, client_.get(), this);
  const int result = adv.exec();

  if (result == QDialog::Accepted) {
    PopulateAllUiFromState();
    if (adv.has_unapplied_edits()) {
      MarkDirty();
    } else if (adv.applied_to_disk()) {
      has_unapplied_edits_ = false;
      if (QPushButton* apply_btn =
              button_box_->button(QDialogButtonBox::Apply)) {
        apply_btn->setEnabled(false);
      }
    }
  } else if (adv.applied_to_disk()) {
    ReloadFromDisk();
  } else if (state_.disk_artifacts_modified) {
    RefreshModelAvailabilityStatus();
    RefreshStatsSummary();
  }

  if (config_watch_timer_ != nullptr) {
    config_watch_timer_->start(1000);
  }
}

void ConfigDialog::OnCheckConfigModified() {
  if (state_.gru_config_path.empty() || has_unapplied_edits_) return;
  const int64_t current_mtime =
      config::GruConfigManager::GetFileMtime(state_.gru_config_path);
  if (current_mtime > 0 && current_mtime != state_.gru_config_mtime) {
    ReloadGruConfigFromDiskIntoState(&state_);
    PopulateAllUiFromState();
  }
}

}  // namespace gui
}  // namespace mozc
