//
//  SceneConversionStrategy.swift
//  apple-3d
//
//  A strategy turns a source image into a renderable SpatialScene. M1 uses
//  SingleLayerStrategy; M2 will add LayeredStrategy. The renderer only ever
//  consumes `SpatialScene`, so strategies can be swapped without touching it.
//

import Metal
import CoreGraphics

nonisolated protocol SceneConversionStrategy: Sendable {
    var displayName: String { get }
    func convert(
        image: CGImage,
        device: MTLDevice,
        progress: @Sendable @escaping (ConversionProgress) -> Void
    ) async throws -> SpatialScene
}
