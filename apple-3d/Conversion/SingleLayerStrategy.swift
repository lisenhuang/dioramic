//
//  SingleLayerStrategy.swift
//  apple-3d
//
//  M1 pipeline: estimate depth, normalize, build one displaced layer. Already
//  produces a convincing parallax effect for the small viewing range we use.
//

import Metal
import CoreGraphics

nonisolated struct SingleLayerStrategy: SceneConversionStrategy {
    var displayName: String { "Single layer" }

    /// Flip if depth comes out inverted (near/far swapped) on this model build.
    var invertDepth: Bool = false

    func convert(
        image: CGImage,
        device: MTLDevice,
        progress: @Sendable @escaping (ConversionProgress) -> Void
    ) async throws -> SpatialScene {

        progress(ConversionProgress(stage: .estimatingDepth, fraction: 0.15))
        let rawDepth = try await DepthEstimator.shared.estimate(image)

        progress(ConversionProgress(stage: .estimatingDepth, fraction: 0.55))
        let (depth, stats) = DepthPostProcess.normalize(rawDepth, invert: invertDepth)

        progress(ConversionProgress(stage: .buildingTextures, fraction: 0.7))
        let color = try TextureFactory.colorTexture(from: image, device: device)
        let disparity = try TextureFactory.disparityTexture(from: depth, device: device)

        progress(ConversionProgress(stage: .buildingTextures, fraction: 1.0))

        // Flat images (screenshots, documents) get almost no depth so the effect
        // doesn't look wrong. spread is the raw p98-p2 disparity range.
        let depthScaleHint = min(1, stats.spread / 0.2)

        let layer = SceneLayer(color: color, disparity: disparity, isForeground: false)
        return SpatialScene(
            layers: [layer],
            imageAspect: Float(image.width) / Float(image.height),
            subjectDisparity: stats.subjectDisparity,
            depthScaleHint: max(0.05, depthScaleHint))
    }
}
