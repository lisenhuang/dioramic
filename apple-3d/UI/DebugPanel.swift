//
//  DebugPanel.swift
//  apple-3d
//
//  Live tuning of the parallax "feel" — used to match the iOS 26 Photos app
//  side-by-side on device. Opened with a long-press in the viewer.
//

import SwiftUI

struct DebugPanel: View {
    @Binding var tuning: ParallaxTuning
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Depth") {
                    slider("Depth scale", value: $tuning.depthScale, range: 0...0.4)
                    Toggle("Invert depth (near/far)", isOn: $tuning.invertDepth)
                }
                Section("Parallax") {
                    slider("Max offset", value: $tuning.maxOffset, range: 0...0.15)
                    slider("Max angle°", value: maxAngleDegrees, range: 3...30)
                    slider("Smoothing", value: $tuning.smoothingTau, range: 0.02...0.3)
                    slider("Overscan", value: $tuning.overscan, range: 1...1.15)
                    Toggle("Invert X", isOn: $tuning.invertX)
                    Toggle("Invert Y", isOn: $tuning.invertY)
                }
                Section("Mesh") {
                    Stepper("Grid cells: \(tuning.gridCells)",
                            value: $tuning.gridCells, in: 64...512, step: 64)
                }
                Section {
                    Button("Reset to defaults") { tuning = ParallaxTuning() }
                }
            }
            .navigationTitle("Tuning")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }

    private var maxAngleDegrees: Binding<Float> {
        Binding(get: { tuning.maxAngle * 180 / .pi },
                set: { tuning.maxAngle = $0 * .pi / 180 })
    }

    private func slider(_ label: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                Spacer()
                Text(String(format: "%.3f", value.wrappedValue))
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }
            .font(.footnote)
            Slider(value: value, in: range)
        }
    }
}
