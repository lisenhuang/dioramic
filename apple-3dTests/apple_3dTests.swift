//
//  apple_3dTests.swift
//  apple-3dTests
//
//  End-to-end validation of the conversion + render pipeline. The depth model
//  and the deterministic render path are tested separately so ML variability
//  can't mask a render regression.
//

import Testing
import Foundation
import Metal
import CoreGraphics
@testable import apple_3d

@MainActor
struct apple_3dTests {

    // MARK: - Depth model

    @Test func depthModelProducesUsableMap() async throws {
        try #require(MetalContext.isSupported)
        let image = TestSupport.makeImage(width: 640, height: 480)

        let raw = try await DepthEstimator.shared.estimate(image)

        #expect(raw.width > 0 && raw.height > 0)
        #expect(raw.values.count == raw.width * raw.height)
        // The model produced varying depth (not a constant plane). If this fails,
        // the probe diagnostic shows raw output-buffer stats.
        if raw.values.min() == raw.values.max() {
            let p = try await DepthEstimator.shared.probe(image)
            let fourCC = String(format: "%08x", p.fourCC)
            let msg = "degenerate depth: output=\(p.outputName) fourCC=\(fourCC) size=\(p.width)x\(p.height) nonZero=\(p.nonZeroBytes)/\(p.totalBytes) allowed=\(p.allowedSizes) chosen=\(p.chosenInput)"
            Issue.record(Comment(rawValue: msg))
        }

        let (norm, stats) = DepthPostProcess.normalize(raw)
        #expect(norm.values.allSatisfy { $0 >= 0 && $0 <= 1 && $0.isFinite })
        #expect(stats.subjectDisparity >= 0 && stats.subjectDisparity <= 1)
    }

    // MARK: - Full conversion

    @Test func singleLayerStrategyBuildsScene() async throws {
        try #require(MetalContext.isSupported)
        let image = TestSupport.makeImage(width: 512, height: 512)
        let progress = ProgressBox()
        let scene = try await SingleLayerStrategy().convert(
            image: image, device: MetalContext.shared.device
        ) { p in progress.set(p.fraction) }

        #expect(!scene.layers.isEmpty)
        #expect(scene.layers[0].color.width == 512)
        #expect(scene.layers[0].disparity.pixelFormat == .r16Float)
        #expect(abs(scene.imageAspect - 1) < 0.01)
        #expect(progress.last > 0)
    }

    // MARK: - Deterministic render + parallax

    @Test func parallaxShiftsPixelsBetweenViewpoints() throws {
        try #require(MetalContext.isSupported)
        let device = MetalContext.shared.device

        // A scene with a strong near/far gradient so viewpoint changes are visible.
        let scene = try TestSupport.gradientScene(device: device)
        let renderer = SpatialRenderer(scene: scene,
                                       motion: MotionParallaxController(),
                                       tuning: ParallaxTuning())

        let left = try #require(renderer.renderOffscreen(width: 300, height: 300, offset: SIMD2(-1, 0)))
        let right = try #require(renderer.renderOffscreen(width: 300, height: 300, offset: SIMD2(1, 0)))

        let a = TestSupport.readBGRA(left)
        let b = TestSupport.readBGRA(right)

        // Frame is not blank (something was drawn).
        #expect(a.contains { $0 != 0 })
        // Tilting to opposite extremes moves a meaningful fraction of pixels.
        var changed = 0
        for i in stride(from: 0, to: a.count, by: 4) where a[i] != b[i] { changed += 1 }
        let fraction = Double(changed) / Double(a.count / 4)
        #expect(fraction > 0.02, "parallax changed only \(fraction * 100)% of pixels")
    }

    @Test func foregroundLayerWinsOverNearerBackgroundDepth() throws {
        try #require(MetalContext.isSupported)
        let device = MetalContext.shared.device
        let w = 128, h = 128

        let near = DepthMap(width: w, height: h, values: [Float](repeating: 1, count: w * h))
        let far = DepthMap(width: w, height: h, values: [Float](repeating: 0, count: w * h))
        let opaque = DepthMap(width: w, height: h, values: [Float](repeating: 1, count: w * h))
        let red = try TextureFactory.colorTexture(
            from: TestSupport.solidImage(CGColor(red: 1, green: 0, blue: 0, alpha: 1), width: w, height: h),
            device: device)
        let blue = try TextureFactory.colorTexture(
            from: TestSupport.solidImage(CGColor(red: 0, green: 0, blue: 1, alpha: 1), width: w, height: h),
            device: device)
        let background = SceneLayer(color: red,
                                    disparity: try TextureFactory.disparityTexture(from: near, device: device),
                                    isForeground: false)
        let foreground = SceneLayer(color: blue,
                                    disparity: try TextureFactory.disparityTexture(from: far, device: device),
                                    isForeground: true,
                                    matte: try TextureFactory.disparityTexture(from: opaque, device: device))
        let scene = SpatialScene(layers: [background, foreground], imageAspect: 1,
                                 subjectDisparity: 0.5, depthScaleHint: 1)
        let renderer = SpatialRenderer(scene: scene,
                                       motion: MotionParallaxController(),
                                       tuning: ParallaxTuning())
        let output = try #require(renderer.renderOffscreen(
            width: w, height: h, offset: SIMD2<Float>(0, 0)))
        let bytes = TestSupport.readBGRA(output)
        let center = ((h / 2) * w + (w / 2)) * 4

        // The red background is geometrically nearer. The blue semantic
        // foreground still needs to be visible, otherwise bad fill depth can
        // punch a hole through the subject silhouette.
        #expect(bytes[center] > bytes[center + 2], "foreground was rejected by background depth")
    }

    @Test func maskResamplingPreservesSoftEdges() {
        let mask = SubjectMasker.Mask(width: 2, height: 2, values: [0, 1, 1, 0])
        let sampled = SubjectMasker.resample(mask, toWidth: 3, toHeight: 3)

        // The central output sample lies exactly between all four input pixels.
        // Nearest-neighbour resampling would return a hard 0 or 1 here.
        #expect(abs(sampled.values[4] - 0.5) < 0.01)
    }
}

// MARK: - Helpers

/// Thread-safe progress capture for the @Sendable conversion callback.
final class ProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0.0
    func set(_ v: Double) { lock.withLock { value = v } }
    var last: Double { lock.withLock { value } }
}

enum TestSupport {
    /// A structured RGB image (diagonal bands + a bright square) so depth and
    /// color both have structure.
    static func makeImage(width: Int, height: Int) -> CGImage {
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                            bytesPerRow: 0, space: cs,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        for y in 0..<height {
            for x in 0..<width {
                let r = CGFloat(x) / CGFloat(width)
                let g = CGFloat(y) / CGFloat(height)
                let b = CGFloat((x + y) % 256) / 255
                ctx.setFillColor(red: r, green: g, blue: b, alpha: 1)
                ctx.fill(CGRect(x: x, y: y, width: 1, height: 1))
            }
        }
        ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        ctx.fill(CGRect(x: width / 3, y: height / 3, width: width / 3, height: height / 3))
        return ctx.makeImage()!
    }

    static func solidImage(_ color: CGColor, width: Int, height: Int) -> CGImage {
        let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(color)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return ctx.makeImage()!
    }

    /// Builds a SpatialScene directly from a synthetic vertical disparity gradient
    /// (top = near, bottom = far) — deterministic, independent of the ML model.
    static func gradientScene(device: MTLDevice) throws -> SpatialScene {
        let w = 128, h = 128
        var values = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let d = 1 - Float(y) / Float(h - 1)   // 1 at top, 0 at bottom
            for x in 0..<w { values[y * w + x] = d }
        }
        let depth = DepthMap(width: w, height: h, values: values)
        let color = try TextureFactory.colorTexture(from: makeImage(width: w, height: h), device: device)
        let disparity = try TextureFactory.disparityTexture(from: depth, device: device)
        let layer = SceneLayer(color: color, disparity: disparity, isForeground: false)
        return SpatialScene(layers: [layer], imageAspect: 1, subjectDisparity: 0.5, depthScaleHint: 1)
    }

    static func readBGRA(_ texture: MTLTexture) -> [UInt8] {
        let w = texture.width, h = texture.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        bytes.withUnsafeMutableBytes { ptr in
            texture.getBytes(ptr.baseAddress!, bytesPerRow: w * 4,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        return bytes
    }
}
