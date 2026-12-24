// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

#import "renderer/mac/LiveAlertWindow.h"

#include <cmath>

#import "renderer/MoGRUCandidateUI-Swift.h"
#include "protocol/commands.pb.h"

namespace mozc {
namespace renderer {
namespace mac {

LiveAlertWindow::LiveAlertWindow() : preferred_size_(NSZeroSize) {}

LiveAlertWindow::~LiveAlertWindow() = default;

Size LiveAlertWindow::GetWindowSize() const {
  return Size(preferred_size_.width, preferred_size_.height);
}

void LiveAlertWindow::InitWindow() {
  RendererBaseWindow::InitWindow();
  [window_ setStyleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel];
  [window_ setBackgroundColor:NSColor.clearColor];
  [window_ setOpaque:NO];
  [window_ setHasShadow:YES];
  [window_ setIgnoresMouseEvents:YES];
}

void LiveAlertWindow::MoveWindow(const NSPoint &point) {
  const NSRect frame = {point, preferred_size_};
  if (!NSEqualRects([window_ frame], frame)) {
    [window_ setFrame:frame display:NO animate:NO];
    [window_ invalidateShadow];
  }
}

void LiveAlertWindow::Show() {
  if (!window_) {
    InitWindow();
  }
  MoveWindow([window_ frame].origin);
  [view_ layoutSubtreeIfNeeded];
  [window_ orderFrontRegardless];
}

void LiveAlertWindow::SetPreedit(const commands::Preedit &preedit) {
  if (!window_) {
    InitWindow();
  }

  std::string serialized;
  if (preedit.SerializeToString(&serialized) &&
      !last_serialized_preedit_.empty() &&
      serialized == last_serialized_preedit_) {
    return;
  }
  last_serialized_preedit_ = std::move(serialized);

  NSMutableArray<MoGRULiveAlertDiffItem *> *diff_items =
      [NSMutableArray arrayWithCapacity:preedit.live_alert_diffs_size()];
  for (const auto &diff : preedit.live_alert_diffs()) {
    if (diff.zenzai_value().empty() || diff.gru_value().empty()) {
      continue;
    }
    NSString *reading =
        [[NSString alloc] initWithBytes:diff.reading().data()
                                 length:diff.reading().size()
                               encoding:NSUTF8StringEncoding];
    NSString *zenz_val =
        [[NSString alloc] initWithBytes:diff.zenzai_value().data()
                                 length:diff.zenzai_value().size()
                               encoding:NSUTF8StringEncoding];
    NSString *gru_val =
        [[NSString alloc] initWithBytes:diff.gru_value().data()
                                 length:diff.gru_value().size()
                               encoding:NSUTF8StringEncoding];
    if (!zenz_val || !gru_val) {
      continue;
    }
    NSString *left_label =
        diff.has_left_label() && !diff.left_label().empty()
            ? [[NSString alloc] initWithBytes:diff.left_label().data()
                                       length:diff.left_label().size()
                                     encoding:NSUTF8StringEncoding]
            : @"Zenz";
    NSString *right_label =
        diff.has_right_label() && !diff.right_label().empty()
            ? [[NSString alloc] initWithBytes:diff.right_label().data()
                                       length:diff.right_label().size()
                                     encoding:NSUTF8StringEncoding]
            : @"GRU";
    [diff_items addObject:[[MoGRULiveAlertDiffItem alloc]
                              initWithReading:(reading ? reading : @"")
                                  zenzaiValue:zenz_val
                                     gruValue:gru_val
                                    leftLabel:(left_label ? left_label : @"Zenz")
                                   rightLabel:(right_label ? right_label : @"GRU")
                                   activeSide:(NSInteger)diff.active_side()]];
  }

  NSMutableArray<MoGRUPreeditSegmentItem *> *seg_items =
      [NSMutableArray arrayWithCapacity:preedit.segment_size()];
  for (const auto &segment : preedit.segment()) {
    NSString *text =
        [[NSString alloc] initWithBytes:segment.value().data()
                                 length:segment.value().size()
                               encoding:NSUTF8StringEncoding];
    if (!text || text.length == 0) {
      continue;
    }
    const BOOL highlighted =
        (segment.annotation() == commands::Preedit::Segment::HIGHLIGHT);
    [seg_items addObject:[[MoGRUPreeditSegmentItem alloc]
                             initWithText:text
                            isHighlighted:highlighted]];
  }

  MoGRULiveAlertView *alert_view = (MoGRULiveAlertView *)view_;
  [alert_view updateWithDiffs:diff_items segments:seg_items];
  const NSSize size = alert_view.preferredSize;
  preferred_size_ = NSMakeSize(std::ceil(size.width), std::ceil(size.height));
}

void LiveAlertWindow::ResetView() {
  view_ = [[MoGRULiveAlertView alloc] initWithFrame:NSMakeRect(0, 0, 1, 1)];
}

}  // namespace mac
}  // namespace renderer
}  // namespace mozc
