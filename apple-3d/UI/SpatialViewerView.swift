//
//  SpatialViewerView.swift
//  apple-3d
//
//  Full-screen 3D viewer. Device motion drives the parallax; drag overrides it
//  (and is the Simulator path). Double-tap recenters; long-press opens the
//  debug tuning panel.
//

import SwiftUI

struct SpatialViewerView: View {
    let scene: SpatialScene
    @Environment(AppModel.self) private var app

    @State private var motion = MotionParallaxController()
    @State private var tuning = ParallaxTuning()
    @State private var showDebug = false
    @State private var showHint = true

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            SpatialMetalView(scene: scene, motion: motion, tuning: tuning)
                .ignoresSafeArea()
                .gesture(
                    DragGesture()
                        .onChanged { value in
                            let x = tanh(Float(value.translation.width) / 150)
                            let y = tanh(-Float(value.translation.height) / 150)
                            motion.setDrag(SIMD2<Float>(x, y))
                        }
                        .onEnded { _ in motion.setDrag(nil) }
                )
                .onTapGesture(count: 2) { motion.recenter() }
                .onLongPressGesture(minimumDuration: 0.7) { showDebug = true }

            overlay
        }
        .statusBarHidden()
        .onAppear {
            motion.tuning = tuning
            motion.start()
        }
        .onDisappear { motion.stop() }
        .onChange(of: tuning) { _, newValue in motion.tuning = newValue }
        .task {
            try? await Task.sleep(for: .seconds(2.5))
            withAnimation { showHint = false }
        }
        .sheet(isPresented: $showDebug) {
            DebugPanel(tuning: $tuning)
                .presentationDetents([.medium, .large])
        }
    }

    private var qualityBinding: Binding<AppModel.Quality> {
        Binding(get: { app.quality },
                set: { newValue in Task { await app.reconvert(quality: newValue) } })
    }

    private var overlay: some View {
        VStack {
            HStack {
                Button { app.reset() } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.title)
                        .foregroundStyle(.white.opacity(0.85))
                        .shadow(radius: 4)
                }
                Spacer()
                Picker("Quality", selection: qualityBinding) {
                    ForEach(AppModel.Quality.allCases, id: \.self) { q in
                        Text(q.rawValue).tag(q)
                    }
                }
                .pickerStyle(.segmented)
                .fixedSize()
            }
            .padding()

            Spacer()

            if showHint {
                Label("Move your iPhone to look around", systemImage: "iphone.gen3.radiowaves.left.and.right")
                    .font(.callout)
                    .foregroundStyle(.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial, in: .capsule)
                    .padding(.bottom, 44)
                    .transition(.opacity)
            }
        }
    }
}
