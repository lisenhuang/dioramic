//
//  SpatialMetalView.swift
//  apple-3d
//
//  SwiftUI bridge to the MTKView + SpatialRenderer.
//

import SwiftUI
import MetalKit

struct SpatialMetalView: UIViewRepresentable {
    let scene: SpatialScene
    let motion: MotionParallaxController
    var tuning: ParallaxTuning

    func makeCoordinator() -> SpatialRenderer {
        SpatialRenderer(scene: scene, motion: motion, tuning: tuning)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.delegate = context.coordinator
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.preferredFramesPerSecond = 120
        view.isOpaque = true
        view.backgroundColor = .black
        view.clearColor = MTLClearColorMake(0, 0, 0, 1)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.tuning = tuning
        context.coordinator.updateScene(scene)
    }
}
