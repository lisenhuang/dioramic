//
//  VisualDumpTests.swift
//  apple-3dTests
//
//  Not a pass/fail test — runs photos through both pipelines and attaches PNGs
//  so single-layer vs. layered output can be compared visually. Run explicitly:
//    -only-testing:apple-3dTests/VisualDumpTests
//  then extract with: xcrun xcresulttool export attachments ...
//

import Testing
import Metal
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Foundation
@testable import apple_3d

@MainActor
struct VisualDumpTests {

    @Test func compareSingleVsLayered() async throws {
        try #require(MetalContext.isSupported)

        // Prefer a portrait (the reported failure case); fall back to the wallpaper.
        let image = VisualSupport.loadHostImage("/tmp/apple3d_subject.jpg")
            ?? VisualSupport.loadHostImage("/System/Library/CoreServices/DefaultDesktop.heic")
            ?? TestSupport.makeImage(width: 1024, height: 768)

        if let d = VisualSupport.pngData(image) { Attachment.record(d, named: "source.png") }

        // The foreground mask actually used (Vision or the depth fallback).
        let raw = try await DepthEstimator.shared.estimate(image)
        let (depth, _) = DepthPostProcess.normalize(raw)
        if let mask = LayeredStrategy.foregroundMask(image: image, depth: depth),
           let d = VisualSupport.pngData(VisualSupport.grayImage(mask, w: depth.width, h: depth.height)) {
            Attachment.record(d, named: "mask.png")
        }

        let device = MetalContext.shared.device
        try await dump(SingleLayerStrategy(), tag: "single", image: image, device: device)
        try await dump(LayeredStrategy(), tag: "layered", image: image, device: device)
    }

    private func dump(_ strategy: some SceneConversionStrategy, tag: String,
                      image: CGImage, device: MTLDevice) async throws {
        let scene = try await strategy.convert(image: image, device: device) { _ in }
        let renderer = SpatialRenderer(scene: scene, motion: MotionParallaxController(), tuning: ParallaxTuning())
        // Strong offset so the artifact (or its absence) is obvious.
        for (name, off) in [("left", SIMD2<Float>(-1, 0)), ("right", SIMD2<Float>(1, 0))] {
            let tex = try #require(renderer.renderOffscreen(width: 900, height: 1200, offset: off))
            let data = try #require(VisualSupport.pngData(VisualSupport.bgraImage(tex)))
            Attachment.record(data, named: "\(tag)_\(name).png")
        }
    }
}

enum VisualSupport {
    static func loadHostImage(_ path: String) -> CGImage? {
        guard FileManager.default.isReadableFile(atPath: path),
              let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 2048,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    static func bgraImage(_ texture: MTLTexture) -> CGImage {
        let w = texture.width, h = texture.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        bytes.withUnsafeMutableBytes {
            texture.getBytes($0.baseAddress!, bytesPerRow: w * 4,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let info = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        let ctx = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8,
                            bytesPerRow: w * 4, space: cs, bitmapInfo: info)!
        return ctx.makeImage()!
    }

    static func grayImage(_ values: [Float], w: Int, h: Int) -> CGImage {
        var gray = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) { gray[i] = UInt8(max(0, min(255, values[i] * 255))) }
        let cs = CGColorSpaceCreateDeviceGray()
        let ctx = CGContext(data: &gray, width: w, height: h, bitsPerComponent: 8,
                            bytesPerRow: w, space: cs, bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        return ctx.makeImage()!
    }

    static func pngData(_ image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
