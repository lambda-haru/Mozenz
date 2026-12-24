// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Observation
import SwiftUI

@objc(MoGRULiveAlertDiffItem)
public final class MoGRULiveAlertDiffItem: NSObject {
  @objc public let reading: String
  @objc public let zenzaiValue: String
  @objc public let gruValue: String
  @objc public let leftLabel: String
  @objc public let rightLabel: String
  @objc public let activeSide: Int

  @objc public convenience init(reading: String, zenzaiValue: String, gruValue: String) {
    self.init(
      reading: reading, zenzaiValue: zenzaiValue, gruValue: gruValue,
      leftLabel: "Zenz", rightLabel: "GRU", activeSide: 0
    )
  }

  @objc public convenience init(
    reading: String, zenzaiValue: String, gruValue: String,
    leftLabel: String, rightLabel: String
  ) {
    self.init(
      reading: reading, zenzaiValue: zenzaiValue, gruValue: gruValue,
      leftLabel: leftLabel, rightLabel: rightLabel, activeSide: 0
    )
  }

  @objc public init(
    reading: String, zenzaiValue: String, gruValue: String,
    leftLabel: String, rightLabel: String, activeSide: Int
  ) {
    self.reading = reading
    self.zenzaiValue = zenzaiValue
    self.gruValue = gruValue
    self.leftLabel = leftLabel.isEmpty ? "Zenz" : leftLabel
    self.rightLabel = rightLabel.isEmpty ? "GRU" : rightLabel
    self.activeSide = (activeSide == 1 || activeSide == 2) ? activeSide : 0
    super.init()
  }
}

@objc(MoGRUPreeditSegmentItem)
public final class MoGRUPreeditSegmentItem: NSObject {
  @objc public let text: String
  @objc public let isHighlighted: Bool

  @objc public init(text: String, isHighlighted: Bool) {
    self.text = text
    self.isHighlighted = isHighlighted
    super.init()
  }
}

@MainActor
@Observable
final class LiveAlertModel {
  var diffs: [MoGRULiveAlertDiffItem] = []
  var segments: [MoGRUPreeditSegmentItem] = []
}

private struct FlowRowLayout: Layout {
  let horizontalSpacing: CGFloat
  let verticalSpacing: CGFloat

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let maxWidth = proposal.width ?? 420
    var curX: CGFloat = 0
    var curY: CGFloat = 0
    var rowHeight: CGFloat = 0
    var usedWidth: CGFloat = 0

    for subview in subviews {
      let rawSize = subview.sizeThatFits(ProposedViewSize(width: maxWidth, height: nil))
      let itemWidth = min(rawSize.width, maxWidth)
      if curX > 0 && curX + itemWidth > maxWidth {
        usedWidth = max(usedWidth, curX - horizontalSpacing)
        curY += rowHeight + verticalSpacing
        curX = 0
        rowHeight = 0
      }
      curX += itemWidth + horizontalSpacing
      rowHeight = max(rowHeight, rawSize.height)
    }
    if curX > 0 {
      usedWidth = max(usedWidth, curX - horizontalSpacing)
    }
    return CGSize(width: min(maxWidth, usedWidth), height: curY + rowHeight)
  }

  func placeSubviews(
    in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
  ) {
    let maxWidth = max(1, bounds.width)
    var curX = bounds.minX
    var curY = bounds.minY
    var rowHeight: CGFloat = 0

    for subview in subviews {
      let rawSize = subview.sizeThatFits(ProposedViewSize(width: maxWidth, height: nil))
      let itemWidth = min(rawSize.width, maxWidth)
      if curX > bounds.minX && curX + itemWidth > bounds.maxX + 0.5 {
        curY += rowHeight + verticalSpacing
        curX = bounds.minX
        rowHeight = 0
      }
      subview.place(
        at: CGPoint(x: curX, y: curY),
        proposal: ProposedViewSize(width: itemWidth, height: rawSize.height)
      )
      curX += itemWidth + horizontalSpacing
      rowHeight = max(rowHeight, rawSize.height)
    }
  }
}

private struct DiffBlockView: View {
  @Environment(\.colorScheme) private var colorScheme
  let diff: MoGRULiveAlertDiffItem

  private var isDark: Bool { colorScheme == .dark }

  private var highlightBg: Color {
    isDark
      ? Color(red: 245 / 255, green: 158 / 255, blue: 11 / 255)
      : Color(red: 252 / 255, green: 211 / 255, blue: 77 / 255)
  }
  private var highlightFg: Color {
    Color(red: 17 / 255, green: 24 / 255, blue: 39 / 255)
  }

  var body: some View {
    let leftActive = diff.activeSide == 1
    let rightActive = diff.activeSide == 2
    HStack(spacing: 5) {
      HStack(spacing: 4) {
        Text(diff.leftLabel)
          .font(.system(size: 10.5, weight: .bold))
          .foregroundStyle(
            leftActive
              ? highlightFg
              : (isDark
                ? Color(red: 125 / 255, green: 211 / 255, blue: 252 / 255)
                : Color(red: 29 / 255, green: 78 / 255, blue: 216 / 255))
          )
          .padding(.horizontal, leftActive ? 0 : 5)
          .padding(.vertical, leftActive ? 0 : 1.5)
          .background(
            leftActive
              ? Color.clear
              : (isDark
                ? Color(red: 30 / 255, green: 58 / 255, blue: 95 / 255)
                : Color(red: 219 / 255, green: 234 / 255, blue: 254 / 255)),
            in: RoundedRectangle(cornerRadius: 4)
          )
        Text(diff.zenzaiValue)
          .font(.system(size: 12.5, weight: .semibold))
          .foregroundStyle(
            leftActive
              ? highlightFg
              : (isDark
                ? Color(red: 224 / 255, green: 242 / 255, blue: 254 / 255)
                : Color(red: 17 / 255, green: 24 / 255, blue: 39 / 255))
          )
      }
      .padding(.horizontal, leftActive ? 6 : 0)
      .padding(.vertical, leftActive ? 1.5 : 0)
      .background(leftActive ? highlightBg : Color.clear, in: RoundedRectangle(cornerRadius: 4))
      .opacity(rightActive ? 0.65 : 1.0)
      Text("|")
        .font(.system(size: 12))
        .foregroundStyle(
          isDark
            ? Color(red: 107 / 255, green: 114 / 255, blue: 128 / 255)
            : Color(red: 156 / 255, green: 163 / 255, blue: 175 / 255)
        )
      HStack(spacing: 4) {
        Text(diff.rightLabel)
          .font(.system(size: 10.5, weight: .bold))
          .foregroundStyle(
            rightActive
              ? highlightFg
              : (isDark
                ? Color(red: 252 / 255, green: 211 / 255, blue: 77 / 255)
                : Color(red: 146 / 255, green: 64 / 255, blue: 14 / 255))
          )
          .padding(.horizontal, rightActive ? 0 : 5)
          .padding(.vertical, rightActive ? 0 : 1.5)
          .background(
            rightActive
              ? Color.clear
              : (isDark
                ? Color(red: 69 / 255, green: 26 / 255, blue: 3 / 255)
                : Color(red: 254 / 255, green: 243 / 255, blue: 199 / 255)),
            in: RoundedRectangle(cornerRadius: 4)
          )
        Text(diff.gruValue)
          .font(.system(size: 12.5, weight: .semibold))
          .foregroundStyle(
            rightActive
              ? highlightFg
              : (isDark
                ? Color(red: 253 / 255, green: 230 / 255, blue: 138 / 255)
                : Color(red: 17 / 255, green: 24 / 255, blue: 39 / 255))
          )
      }
      .padding(.horizontal, rightActive ? 6 : 0)
      .padding(.vertical, rightActive ? 1.5 : 0)
      .background(rightActive ? highlightBg : Color.clear, in: RoundedRectangle(cornerRadius: 4))
      .opacity(leftActive ? 0.65 : 1.0)
    }
  }
}

private struct LiveAlertSwiftUIView: View {
  @Environment(\.colorScheme) private var colorScheme
  var model: LiveAlertModel

  private var isDark: Bool { colorScheme == .dark }

  private var preeditAttributedString: AttributedString {
    var result = AttributedString()
    let highlightBg = isDark
      ? Color(red: 245 / 255, green: 158 / 255, blue: 11 / 255)
      : Color(red: 252 / 255, green: 211 / 255, blue: 77 / 255)
    let highlightFg = Color(red: 17 / 255, green: 24 / 255, blue: 39 / 255)
    let normalFg = isDark
      ? Color(red: 244 / 255, green: 244 / 255, blue: 245 / 255)
      : Color(red: 17 / 255, green: 24 / 255, blue: 39 / 255)

    for seg in model.segments {
      var part = AttributedString(seg.text)
      part.swiftUI.underlineStyle = .single
      part.swiftUI.font = .system(size: 14)
      if seg.isHighlighted {
        part.swiftUI.backgroundColor = highlightBg
        part.swiftUI.foregroundColor = highlightFg
      } else {
        part.swiftUI.foregroundColor = normalFg
      }
      result.append(part)
    }
    return result
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 5) {
      Text("⚠ 確認 (Spaceで候補選択)")
        .font(.system(size: 11.5, weight: .bold))
        .foregroundStyle(
          isDark
            ? Color(red: 252 / 255, green: 211 / 255, blue: 77 / 255)
            : Color(red: 180 / 255, green: 83 / 255, blue: 9 / 255)
        )

      if !model.diffs.isEmpty {
        FlowRowLayout(horizontalSpacing: 10, verticalSpacing: 4) {
          ForEach(Array(model.diffs.enumerated()), id: \.offset) { _, diff in
            DiffBlockView(diff: diff)
          }
        }
        .frame(maxWidth: 420, alignment: .leading)
      }

      if !model.segments.isEmpty {
        Text(preeditAttributedString)
          .frame(maxWidth: 420, alignment: .leading)
          .fixedSize(horizontal: false, vertical: true)
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .frame(maxWidth: 444, alignment: .leading)
    .background(
      RoundedRectangle(cornerRadius: 10)
        .fill(
          isDark
            ? Color(red: 24 / 255, green: 24 / 255, blue: 27 / 255, opacity: 0.95)
            : Color(red: 255 / 255, green: 255 / 255, blue: 255 / 255, opacity: 0.97)
        )
    )
    .overlay(
      RoundedRectangle(cornerRadius: 10)
        .strokeBorder(
          isDark
            ? Color(red: 245 / 255, green: 158 / 255, blue: 11 / 255, opacity: 0.95)
            : Color(red: 217 / 255, green: 119 / 255, blue: 6 / 255, opacity: 0.92),
          lineWidth: 2
        )
    )
    .fixedSize(horizontal: false, vertical: true)
  }
}

@MainActor
@objc(MoGRULiveAlertView)
public final class MoGRULiveAlertView: NSView {
  private let model: LiveAlertModel
  private lazy var hostingView = NSHostingView(
    rootView: LiveAlertSwiftUIView(model: model)
  )

  public override init(frame frameRect: NSRect) {
    let model = LiveAlertModel()
    self.model = model
    super.init(frame: frameRect)
    hostingView.autoresizingMask = [.width, .height]
    hostingView.frame = bounds
    addSubview(hostingView)
  }

  public required init?(coder: NSCoder) {
    return nil
  }

  @objc public func update(
    diffs: [MoGRULiveAlertDiffItem],
    segments: [MoGRUPreeditSegmentItem]
  ) {
    model.diffs = diffs
    model.segments = segments
    hostingView.invalidateIntrinsicContentSize()
    hostingView.needsLayout = true
  }

  @objc public var preferredSize: NSSize {
    hostingView.layoutSubtreeIfNeeded()
    return hostingView.fittingSize
  }
}
