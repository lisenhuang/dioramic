//
//  ContentView.swift
//  apple-3d
//
//  Routes between the app's phases.
//

import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            switch app.phase {
            case .idle:
                HomePickerView()
            case .converting(let progress):
                ConversionProgressView(progress: progress)
            case .viewing(let scene):
                SpatialViewerView(scene: scene)
            case .failed(let message):
                FailureView(message: message)
            }
        }
        .task { await DepthEstimator.shared.warmUp() }
    }
}

private struct FailureView: View {
    let message: String
    @Environment(AppModel.self) private var app

    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 48))
                .foregroundStyle(.yellow)
            Text("Couldn't create the scene")
                .font(.headline)
                .foregroundStyle(.white)
            Text(message)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 40)
            Button("Try Another Photo") { app.reset() }
                .buttonStyle(.borderedProminent)
                .padding(.top, 8)
        }
    }
}

#Preview {
    ContentView()
        .environment(AppModel())
}
