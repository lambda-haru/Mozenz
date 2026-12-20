// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

#include "renderer/win32/live_alert_window.h"

#include <d2d1.h>
#include <dwrite.h>
#include <wil/com.h>
#include <wil/resource.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/win32/wide_char.h"
#include "renderer/win32/win32_dpi_util.h"
#include "renderer/win32/win32_font_util.h"

namespace mozc {
namespace renderer {
namespace win32 {
namespace {

constexpr float kBaseMaxContentWidth = 420.0f;
constexpr float kBaseMinContentWidth = 140.0f;
constexpr float kBasePaddingX = 12.0f;
constexpr float kBasePaddingY = 8.0f;
constexpr float kBaseRadius = 10.0f;
constexpr float kBaseBorderWidth = 2.0f;
constexpr float kBaseSectionGap = 5.0f;
constexpr float kBaseHeaderFontSize = 11.5f;
constexpr float kBaseBadgeFontSize = 10.5f;
constexpr float kBaseDiffValueFontSize = 12.5f;
constexpr float kBasePreeditFontSize = 14.0f;
constexpr float kBaseBadgePadX = 6.0f;
constexpr float kBaseBadgePadY = 2.0f;
constexpr float kBaseDiffItemGap = 10.0f;
constexpr float kBaseDiffRowGap = 4.0f;
constexpr float kBasePillInnerGap = 5.0f;
constexpr int kBaseAnchorGap = 6;

constexpr std::wstring_view kAlertHeaderText =
    L"\u26A0 \u78BA\u8A8D (Space\u3067\u5019\u88DC\u9078\u629E)";

bool IsWindowsDarkTheme() {
  DWORD apps_use_light = 1;
  DWORD size = sizeof(apps_use_light);
  if (::RegGetValueW(
          HKEY_CURRENT_USER,
          L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
          L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &apps_use_light,
          &size) == ERROR_SUCCESS) {
    return apps_use_light == 0;
  }
  return false;
}

struct ScopedScreenDC {
  HDC dc = ::GetDC(nullptr);
  ~ScopedScreenDC() {
    if (dc) {
      ::ReleaseDC(nullptr, dc);
    }
  }
};

struct DiffBlockLayout {
  wil::com_ptr<IDWriteTextLayout> zenz_badge;
  wil::com_ptr<IDWriteTextLayout> zenz_val;
  wil::com_ptr<IDWriteTextLayout> sep;
  wil::com_ptr<IDWriteTextLayout> gru_badge;
  wil::com_ptr<IDWriteTextLayout> gru_val;
  float zenz_badge_w = 0.0f;
  float zenz_badge_h = 0.0f;
  float zenz_val_w = 0.0f;
  float zenz_val_h = 0.0f;
  float sep_w = 0.0f;
  float gru_badge_w = 0.0f;
  float gru_badge_h = 0.0f;
  float gru_val_w = 0.0f;
  float gru_val_h = 0.0f;
  float total_w = 0.0f;
  float total_h = 0.0f;
  float x = 0.0f;
  float y = 0.0f;
};

struct PreeditHighlightSpan {
  uint32_t start = 0;
  uint32_t length = 0;
};

void MeasureLayout(IDWriteTextLayout* layout, float* out_w, float* out_h) {
  DWRITE_TEXT_METRICS metrics = {};
  if (layout && SUCCEEDED(layout->GetMetrics(&metrics))) {
    *out_w = std::ceil(metrics.widthIncludingTrailingWhitespace);
    *out_h = std::ceil(metrics.height);
  } else {
    *out_w = 0.0f;
    *out_h = 0.0f;
  }
}

void DrawTextAt(ID2D1RenderTarget* rt, IDWriteTextLayout* layout, float x,
                float y, ID2D1Brush* brush) {
  if (!rt || !layout || !brush) {
    return;
  }
  rt->DrawTextLayout(D2D1::Point2F(x, y), layout, brush,
                     D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT);
}

POINT ComputeCardOrigin(const SIZE& card_size,
                        const POINT& anchor_point,
                        const RECT& exclude_region,
                        const RECT& working_area,
                        bool is_vertical,
                        int gap) {
  const bool has_exclude = exclude_region.right > exclude_region.left &&
                           exclude_region.bottom > exclude_region.top;
  int x = anchor_point.x;
  int y = anchor_point.y + gap;

  const bool has_work = working_area.right > working_area.left &&
                        working_area.bottom > working_area.top;

  if (has_exclude) {
    if (is_vertical) {
      x = exclude_region.right + gap;
      y = exclude_region.top;
      if (has_work && x + card_size.cx > working_area.right &&
          exclude_region.left - gap - card_size.cx >= working_area.left) {
        x = exclude_region.left - gap - card_size.cx;
      }
    } else {
      x = exclude_region.left;
      y = exclude_region.bottom + gap;
      if (has_work && y + card_size.cy > working_area.bottom &&
          exclude_region.top - gap - card_size.cy >= working_area.top) {
        y = exclude_region.top - gap - card_size.cy;
      }
    }
  } else if (has_work && y + card_size.cy > working_area.bottom &&
             anchor_point.y - gap - card_size.cy >= working_area.top) {
    y = anchor_point.y - gap - card_size.cy;
  }

  if (has_work) {
    const int max_x = std::max<int>(working_area.left,
                                    working_area.right - card_size.cx);
    const int max_y = std::max<int>(working_area.top,
                                    working_area.bottom - card_size.cy);
    x = std::clamp<int>(x, working_area.left, max_x);
    y = std::clamp<int>(y, working_area.top, max_y);
  }
  return POINT{x, y};
}

}  // namespace

struct LiveAlertWindow::RenderState {
  wil::com_ptr<ID2D1Factory> d2d_factory;
  wil::com_ptr<ID2D1DCRenderTarget> dc_target;
  wil::com_ptr<IDWriteFactory> dwrite_factory;
};

LiveAlertWindow::LiveAlertWindow()
    : dpi_(96), render_state_(std::make_unique<RenderState>()) {}

LiveAlertWindow::~LiveAlertWindow() = default;

bool LiveAlertWindow::EnsureResources() {
  if (!render_state_->d2d_factory) {
    if (FAILED(::D2D1CreateFactory(
            D2D1_FACTORY_TYPE_SINGLE_THREADED,
            __uuidof(ID2D1Factory),
            nullptr,
            reinterpret_cast<void**>(render_state_->d2d_factory.put())))) {
      return false;
    }
  }
  if (!render_state_->dwrite_factory) {
    if (FAILED(::DWriteCreateFactory(
            DWRITE_FACTORY_TYPE_SHARED,
            __uuidof(IDWriteFactory),
            reinterpret_cast<IUnknown**>(
                render_state_->dwrite_factory.put())))) {
      return false;
    }
  }
  if (!render_state_->dc_target) {
    const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
        D2D1_RENDER_TARGET_TYPE_DEFAULT,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM,
                          D2D1_ALPHA_MODE_PREMULTIPLIED),
        96.0f, 96.0f);
    if (FAILED(render_state_->d2d_factory->CreateDCRenderTarget(
            &props, render_state_->dc_target.put()))) {
      return false;
    }
  }
  return true;
}

void LiveAlertWindow::UpdateLayout(const commands::Preedit& preedit,
                                   const POINT& anchor_point,
                                   const RECT& exclude_region,
                                   const RECT& working_area,
                                   bool is_vertical) {
  if (!IsWindow()) {
    return;
  }
  if (!preedit.is_live_alert() || preedit.segment_size() == 0) {
    ShowWindow(SW_HIDE);
    return;
  }
  if (!EnsureResources()) {
    ShowWindow(SW_HIDE);
    return;
  }

  const POINT dpi_ref =
      (exclude_region.right > exclude_region.left)
          ? POINT{exclude_region.left, exclude_region.top}
          : anchor_point;
  dpi_ = GetDpiForPoint(dpi_ref.x, dpi_ref.y);
  const float scale =
      std::max(1.0f, static_cast<float>(GetDPIScalingFactor(dpi_)));

  const LOGFONTW sys_lf = GetMessageBoxLogFont(dpi_);
  const wchar_t* font_family =
      sys_lf.lfFaceName[0] != L'\0' ? sys_lf.lfFaceName : L"Yu Gothic UI";

  auto create_format =
      [&](DWRITE_FONT_WEIGHT weight,
          float font_size) -> wil::com_ptr<IDWriteTextFormat> {
    wil::com_ptr<IDWriteTextFormat> fmt;
    if (FAILED(render_state_->dwrite_factory->CreateTextFormat(
            font_family, nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL, font_size * scale, L"ja-JP",
            fmt.put()))) {
      return nullptr;
    }
    return fmt;
  };

  wil::com_ptr<IDWriteTextFormat> header_fmt =
      create_format(DWRITE_FONT_WEIGHT_BOLD, kBaseHeaderFontSize);
  wil::com_ptr<IDWriteTextFormat> badge_fmt =
      create_format(DWRITE_FONT_WEIGHT_BOLD, kBaseBadgeFontSize);
  wil::com_ptr<IDWriteTextFormat> diff_val_fmt =
      create_format(DWRITE_FONT_WEIGHT_BOLD, kBaseDiffValueFontSize);
  wil::com_ptr<IDWriteTextFormat> preedit_fmt =
      create_format(DWRITE_FONT_WEIGHT_NORMAL, kBasePreeditFontSize);
  if (!header_fmt || !badge_fmt || !diff_val_fmt || !preedit_fmt) {
    ShowWindow(SW_HIDE);
    return;
  }

  preedit_fmt->SetWordWrapping(DWRITE_WORD_WRAPPING_WRAP);
  diff_val_fmt->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
  badge_fmt->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
  header_fmt->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);

  const float max_content_w = kBaseMaxContentWidth * scale;
  const float min_content_w = kBaseMinContentWidth * scale;
  const float pad_x = kBasePaddingX * scale;
  const float pad_y = kBasePaddingY * scale;
  const float section_gap = kBaseSectionGap * scale;
  const float badge_pad_x = kBaseBadgePadX * scale;
  const float badge_pad_y = kBaseBadgePadY * scale;
  const float pill_gap = kBasePillInnerGap * scale;
  const float diff_item_gap = kBaseDiffItemGap * scale;
  const float diff_row_gap = kBaseDiffRowGap * scale;

  wil::com_ptr<IDWriteTextLayout> header_layout;
  if (FAILED(render_state_->dwrite_factory->CreateTextLayout(
          kAlertHeaderText.data(),
          static_cast<UINT32>(kAlertHeaderText.size()),
          header_fmt.get(), max_content_w, 1000.0f * scale,
          header_layout.put()))) {
    ShowWindow(SW_HIDE);
    return;
  }
  float header_w = 0.0f;
  float header_h = 0.0f;
  MeasureLayout(header_layout.get(), &header_w, &header_h);

  // Lay out side-by-side Zenz vs GRU comparison diffs.
  std::vector<DiffBlockLayout> diff_blocks;
  diff_blocks.reserve(preedit.live_alert_diffs_size());
  for (const auto& diff : preedit.live_alert_diffs()) {
    const std::wstring zenz_text =
        ::mozc::win32::Utf8ToWide(diff.zenzai_value());
    const std::wstring gru_text =
        ::mozc::win32::Utf8ToWide(diff.gru_value());
    if (zenz_text.empty() || gru_text.empty()) {
      continue;
    }
    const std::wstring left_badge =
        diff.has_left_label() && !diff.left_label().empty()
            ? ::mozc::win32::Utf8ToWide(diff.left_label())
            : L"Zenz";
    const std::wstring right_badge =
        diff.has_right_label() && !diff.right_label().empty()
            ? ::mozc::win32::Utf8ToWide(diff.right_label())
            : L"GRU";
    DiffBlockLayout block;
    if (FAILED(render_state_->dwrite_factory->CreateTextLayout(
            left_badge.c_str(), static_cast<UINT32>(left_badge.size()),
            badge_fmt.get(), max_content_w, 1000.0f * scale,
            block.zenz_badge.put())) ||
        FAILED(render_state_->dwrite_factory->CreateTextLayout(
            zenz_text.c_str(), static_cast<UINT32>(zenz_text.size()),
            diff_val_fmt.get(), max_content_w, 1000.0f * scale,
            block.zenz_val.put())) ||
        FAILED(render_state_->dwrite_factory->CreateTextLayout(
            L"|", 1, diff_val_fmt.get(), max_content_w, 1000.0f * scale,
            block.sep.put())) ||
        FAILED(render_state_->dwrite_factory->CreateTextLayout(
            right_badge.c_str(), static_cast<UINT32>(right_badge.size()),
            badge_fmt.get(), max_content_w, 1000.0f * scale,
            block.gru_badge.put())) ||
        FAILED(render_state_->dwrite_factory->CreateTextLayout(
            gru_text.c_str(), static_cast<UINT32>(gru_text.size()),
            diff_val_fmt.get(), max_content_w, 1000.0f * scale,
            block.gru_val.put()))) {
      continue;
    }
    float sep_h = 0.0f;
    MeasureLayout(block.zenz_badge.get(), &block.zenz_badge_w,
                  &block.zenz_badge_h);
    MeasureLayout(block.zenz_val.get(), &block.zenz_val_w, &block.zenz_val_h);
    MeasureLayout(block.sep.get(), &block.sep_w, &sep_h);
    MeasureLayout(block.gru_badge.get(), &block.gru_badge_w,
                  &block.gru_badge_h);
    MeasureLayout(block.gru_val.get(), &block.gru_val_w, &block.gru_val_h);

    const float zenz_pill_w = block.zenz_badge_w + 2.0f * badge_pad_x;
    const float gru_pill_w = block.gru_badge_w + 2.0f * badge_pad_x;
    block.total_w = zenz_pill_w + pill_gap + block.zenz_val_w + pill_gap +
                    block.sep_w + pill_gap + gru_pill_w + pill_gap +
                    block.gru_val_w;
    block.total_h = std::max(
        {block.zenz_badge_h + 2.0f * badge_pad_y, block.zenz_val_h,
         block.gru_badge_h + 2.0f * badge_pad_y, block.gru_val_h, sep_h});
    diff_blocks.push_back(std::move(block));
  }

  float diff_section_w = 0.0f;
  float diff_section_h = 0.0f;
  if (!diff_blocks.empty()) {
    float cur_x = 0.0f;
    float cur_y = 0.0f;
    float row_h = 0.0f;
    for (size_t i = 0; i < diff_blocks.size(); ++i) {
      auto& block = diff_blocks[i];
      if (i > 0 && cur_x > 0.0f && cur_x + block.total_w > max_content_w) {
        diff_section_w = std::max(diff_section_w, cur_x - diff_item_gap);
        cur_y += row_h + diff_row_gap;
        cur_x = 0.0f;
        row_h = 0.0f;
      }
      block.x = cur_x;
      block.y = cur_y;
      cur_x += block.total_w + diff_item_gap;
      row_h = std::max(row_h, block.total_h);
    }
    if (cur_x > 0.0f) {
      diff_section_w = std::max(diff_section_w, cur_x - diff_item_gap);
    }
    diff_section_h = cur_y + row_h;
  }

  // Build preedit string and highlight spans.
  std::wstring preedit_text;
  std::vector<PreeditHighlightSpan> highlight_spans;
  for (const auto& segment : preedit.segment()) {
    const std::wstring seg_w = ::mozc::win32::Utf8ToWide(segment.value());
    if (seg_w.empty()) {
      continue;
    }
    const uint32_t start = static_cast<uint32_t>(preedit_text.size());
    const uint32_t len = static_cast<uint32_t>(seg_w.size());
    preedit_text.append(seg_w);
    if (segment.annotation() == commands::Preedit::Segment::HIGHLIGHT) {
      highlight_spans.push_back({start, len});
    }
  }
  if (preedit_text.empty()) {
    ShowWindow(SW_HIDE);
    return;
  }

  wil::com_ptr<IDWriteTextLayout> preedit_layout;
  if (FAILED(render_state_->dwrite_factory->CreateTextLayout(
          preedit_text.c_str(), static_cast<UINT32>(preedit_text.size()),
          preedit_fmt.get(), max_content_w, 1000.0f * scale,
          preedit_layout.put()))) {
    ShowWindow(SW_HIDE);
    return;
  }
  preedit_layout->SetUnderline(
      TRUE, {0, static_cast<UINT32>(preedit_text.size())});

  float preedit_w = 0.0f;
  float preedit_h = 0.0f;
  MeasureLayout(preedit_layout.get(), &preedit_w, &preedit_h);

  const float content_w = std::min(
      max_content_w,
      std::max({min_content_w, header_w, diff_section_w, preedit_w}));
  const float header_y = pad_y;
  float next_y = header_y + header_h + section_gap;
  const float diff_y = next_y;
  if (!diff_blocks.empty()) {
    next_y = diff_y + diff_section_h + section_gap;
  }
  const float preedit_y = next_y;

  const int card_w =
      std::max(1, static_cast<int>(std::ceil(content_w + 2.0f * pad_x)));
  const int card_h =
      std::max(1, static_cast<int>(std::ceil(preedit_y + preedit_h + pad_y)));

  // Prepare 32bpp premultiplied DIB for UpdateLayeredWindow.
  BITMAPINFO bmi = {};
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = card_w;
  bmi.bmiHeader.biHeight = -card_h;
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;

  ScopedScreenDC screen_dc;
  wil::unique_hdc mem_dc(::CreateCompatibleDC(screen_dc.dc));
  void* bits = nullptr;
  wil::unique_hbitmap dib(::CreateDIBSection(mem_dc.get(), &bmi, DIB_RGB_COLORS,
                                             &bits, nullptr, 0));
  if (!screen_dc.dc || !mem_dc || !dib) {
    ShowWindow(SW_HIDE);
    return;
  }

  HGDIOBJ prev_bmp = ::SelectObject(mem_dc.get(), dib.get());
  RECT bind_rect = {0, 0, card_w, card_h};
  if (FAILED(render_state_->dc_target->BindDC(mem_dc.get(), &bind_rect))) {
    ::SelectObject(mem_dc.get(), prev_bmp);
    ShowWindow(SW_HIDE);
    return;
  }

  ID2D1DCRenderTarget* rt = render_state_->dc_target.get();
  wil::com_ptr<ID2D1SolidColorBrush> bg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> border_brush;
  wil::com_ptr<ID2D1SolidColorBrush> header_brush;
  wil::com_ptr<ID2D1SolidColorBrush> zenz_bg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> zenz_fg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> zenz_val_brush;
  wil::com_ptr<ID2D1SolidColorBrush> sep_brush;
  wil::com_ptr<ID2D1SolidColorBrush> gru_bg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> gru_fg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> gru_val_brush;
  wil::com_ptr<ID2D1SolidColorBrush> preedit_brush;
  wil::com_ptr<ID2D1SolidColorBrush> highlight_bg_brush;
  wil::com_ptr<ID2D1SolidColorBrush> highlight_fg_brush;

  const bool is_dark = IsWindowsDarkTheme();
  const D2D1::ColorF bg_color = is_dark ? D2D1::ColorF(0x18181B, 0.95f)
                                        : D2D1::ColorF(0xFFFFFF, 0.97f);
  const D2D1::ColorF border_color = is_dark ? D2D1::ColorF(0xF59E0B, 0.95f)
                                            : D2D1::ColorF(0xD97706, 0.92f);
  const D2D1::ColorF header_color =
      is_dark ? D2D1::ColorF(0xFCD34D, 1.0f) : D2D1::ColorF(0xB45309, 1.0f);
  const D2D1::ColorF left_bg_color =
      is_dark ? D2D1::ColorF(0x1E3A5F, 1.0f) : D2D1::ColorF(0xDBEAFE, 1.0f);
  const D2D1::ColorF left_fg_color =
      is_dark ? D2D1::ColorF(0x7DD3FC, 1.0f) : D2D1::ColorF(0x1D4ED8, 1.0f);
  const D2D1::ColorF left_val_color =
      is_dark ? D2D1::ColorF(0xE0F2FE, 1.0f) : D2D1::ColorF(0x111827, 1.0f);
  const D2D1::ColorF sep_color =
      is_dark ? D2D1::ColorF(0x6B7280, 1.0f) : D2D1::ColorF(0x9CA3AF, 1.0f);
  const D2D1::ColorF right_bg_color =
      is_dark ? D2D1::ColorF(0x451A03, 1.0f) : D2D1::ColorF(0xFEF3C7, 1.0f);
  const D2D1::ColorF right_fg_color =
      is_dark ? D2D1::ColorF(0xFCD34D, 1.0f) : D2D1::ColorF(0x92400E, 1.0f);
  const D2D1::ColorF right_val_color =
      is_dark ? D2D1::ColorF(0xFDE68A, 1.0f) : D2D1::ColorF(0x111827, 1.0f);
  const D2D1::ColorF preedit_color =
      is_dark ? D2D1::ColorF(0xF4F4F5, 1.0f) : D2D1::ColorF(0x111827, 1.0f);
  const D2D1::ColorF highlight_bg_color =
      is_dark ? D2D1::ColorF(0xF59E0B, 1.0f) : D2D1::ColorF(0xFCD34D, 1.0f);
  const D2D1::ColorF highlight_fg_color = D2D1::ColorF(0x111827, 1.0f);

  if (FAILED(rt->CreateSolidColorBrush(bg_color, bg_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(border_color, border_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(header_color, header_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(left_bg_color, zenz_bg_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(left_fg_color, zenz_fg_brush.put())) ||
      FAILED(
          rt->CreateSolidColorBrush(left_val_color, zenz_val_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(sep_color, sep_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(right_bg_color, gru_bg_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(right_fg_color, gru_fg_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(right_val_color, gru_val_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(preedit_color, preedit_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(highlight_bg_color,
                                       highlight_bg_brush.put())) ||
      FAILED(rt->CreateSolidColorBrush(highlight_fg_color,
                                       highlight_fg_brush.put()))) {
    ::SelectObject(mem_dc.get(), prev_bmp);
    ShowWindow(SW_HIDE);
    return;
  }

  for (const PreeditHighlightSpan& span : highlight_spans) {
    preedit_layout->SetDrawingEffect(highlight_fg_brush.get(),
                                     {span.start, span.length});
  }

  rt->BeginDraw();
  rt->Clear(D2D1::ColorF(0, 0.0f));

  const float border_w = kBaseBorderWidth * scale;
  const float half_border = border_w * 0.5f;
  const D2D1_ROUNDED_RECT card_rect = D2D1::RoundedRect(
      D2D1::RectF(half_border, half_border, card_w - half_border,
                  card_h - half_border),
      kBaseRadius * scale, kBaseRadius * scale);
  rt->FillRoundedRectangle(card_rect, bg_brush.get());
  rt->DrawRoundedRectangle(card_rect, border_brush.get(), border_w);

  DrawTextAt(rt, header_layout.get(), pad_x, header_y, header_brush.get());

  // Draw Zenz vs GRU side-by-side comparison pills.
  const float pill_radius = 4.0f * scale;
  for (const DiffBlockLayout& block : diff_blocks) {
    float cx = pad_x + block.x;
    const float row_cy = diff_y + block.y + block.total_h * 0.5f;

    // Zenz badge + value
    const float z_pill_w = block.zenz_badge_w + 2.0f * badge_pad_x;
    const float z_pill_h = block.zenz_badge_h + 2.0f * badge_pad_y;
    const D2D1_ROUNDED_RECT z_pill = D2D1::RoundedRect(
        D2D1::RectF(cx, row_cy - z_pill_h * 0.5f, cx + z_pill_w,
                    row_cy + z_pill_h * 0.5f),
        pill_radius, pill_radius);
    rt->FillRoundedRectangle(z_pill, zenz_bg_brush.get());
    DrawTextAt(rt, block.zenz_badge.get(), cx + badge_pad_x,
               row_cy - block.zenz_badge_h * 0.5f, zenz_fg_brush.get());
    cx += z_pill_w + pill_gap;

    DrawTextAt(rt, block.zenz_val.get(), cx, row_cy - block.zenz_val_h * 0.5f,
               zenz_val_brush.get());
    cx += block.zenz_val_w + pill_gap;

    DrawTextAt(rt, block.sep.get(), cx, row_cy - block.zenz_val_h * 0.5f,
               sep_brush.get());
    cx += block.sep_w + pill_gap;

    // GRU badge + value
    const float g_pill_w = block.gru_badge_w + 2.0f * badge_pad_x;
    const float g_pill_h = block.gru_badge_h + 2.0f * badge_pad_y;
    const D2D1_ROUNDED_RECT g_pill = D2D1::RoundedRect(
        D2D1::RectF(cx, row_cy - g_pill_h * 0.5f, cx + g_pill_w,
                    row_cy + g_pill_h * 0.5f),
        pill_radius, pill_radius);
    rt->FillRoundedRectangle(g_pill, gru_bg_brush.get());
    DrawTextAt(rt, block.gru_badge.get(), cx + badge_pad_x,
               row_cy - block.gru_badge_h * 0.5f, gru_fg_brush.get());
    cx += g_pill_w + pill_gap;

    DrawTextAt(rt, block.gru_val.get(), cx, row_cy - block.gru_val_h * 0.5f,
               gru_val_brush.get());
  }

  // Highlight background boxes for flagged preedit segments.
  for (const PreeditHighlightSpan& span : highlight_spans) {
    UINT32 hit_count = 0;
    preedit_layout->HitTestTextRange(span.start, span.length, pad_x, preedit_y,
                                     nullptr, 0, &hit_count);
    if (hit_count == 0) {
      continue;
    }
    std::vector<DWRITE_HIT_TEST_METRICS> hits(hit_count);
    if (SUCCEEDED(preedit_layout->HitTestTextRange(
            span.start, span.length, pad_x, preedit_y, hits.data(), hit_count,
            &hit_count))) {
      for (UINT32 i = 0; i < hit_count; ++i) {
        const auto& hit = hits[i];
        const D2D1_ROUNDED_RECT bg_box = D2D1::RoundedRect(
            D2D1::RectF(hit.left - 1.0f * scale, hit.top,
                        hit.left + hit.width + 1.0f * scale,
                        hit.top + hit.height),
            3.0f * scale, 3.0f * scale);
        rt->FillRoundedRectangle(bg_box, highlight_bg_brush.get());
      }
    }
  }

  DrawTextAt(rt, preedit_layout.get(), pad_x, preedit_y, preedit_brush.get());

  const HRESULT end_hr = rt->EndDraw();
  if (end_hr == D2DERR_RECREATE_TARGET) {
    render_state_->dc_target.reset();
    ::SelectObject(mem_dc.get(), prev_bmp);
    ShowWindow(SW_HIDE);
    return;
  }

  const SIZE card_size = {card_w, card_h};
  const int gap = static_cast<int>(std::lround(kBaseAnchorGap * scale));
  const POINT origin = ComputeCardOrigin(card_size, anchor_point,
                                         exclude_region, working_area,
                                         is_vertical, gap);

  POINT src_pt = {0, 0};
  POINT dst_pt = origin;
  SIZE wnd_size = card_size;
  BLENDFUNCTION blend = {};
  blend.BlendOp = AC_SRC_OVER;
  blend.SourceConstantAlpha = 255;
  blend.AlphaFormat = AC_SRC_ALPHA;
  ::UpdateLayeredWindow(m_hWnd, screen_dc.dc, &dst_pt, &wnd_size,
                        mem_dc.get(), &src_pt, 0, &blend, ULW_ALPHA);
  ::SelectObject(mem_dc.get(), prev_bmp);

  SetWindowPos(HWND_TOPMOST, origin.x, origin.y, card_w, card_h,
               SWP_NOACTIVATE | SWP_SHOWWINDOW);
}

LRESULT LiveAlertWindow::OnDestroy(UINT msg, WPARAM wparam, LPARAM lparam,
                                   BOOL& handled) {
  render_state_->dc_target.reset();
  handled = FALSE;
  return 0;
}

LRESULT LiveAlertWindow::OnEraseBkgnd(UINT msg, WPARAM wparam, LPARAM lparam,
                                      BOOL& handled) {
  return 1;
}

LRESULT LiveAlertWindow::OnPaint(UINT msg, WPARAM wparam, LPARAM lparam,
                                 BOOL& handled) {
  PAINTSTRUCT ps = {};
  BeginPaint(&ps);
  EndPaint(&ps);
  return 0;
}

}  // namespace win32
}  // namespace renderer
}  // namespace mozc
