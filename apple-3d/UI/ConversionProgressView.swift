//
//  ConversionProgressView.swift
//  apple-3d
//

import SwiftUI

struct ConversionProgressView: View {
    let progress: ConversionProgress

    var body: some View {
        VStack(spacing: 22) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 44, weight: .thin))
                .foregroundStyle(.tint)
                .symbolEffect(.pulse)

            ProgressView(value: progress.fraction)
                .progressViewStyle(.linear)
                .tint(.white)
                .frame(width: 220)

            Text(progress.stage.rawValue)
                .font(.callout)
                .foregroundStyle(.secondary)
                .contentTransition(.opacity)
        }
    }
}
