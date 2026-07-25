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

        // The real Vision matte at its native resolution, plus how soft it is.
        // A hard contour and a soft one need completely different edge handling.
        if let subject = SubjectMasker.mask(for: image) {
            if let d = VisualSupport.pngData(
                VisualSupport.grayImage(subject.values, w: subject.width, h: subject.height)) {
                Attachment.record(d, named: "vision_matte.png")
            }
            var soft = 0, inside = 0
            for v in subject.values {
                if v > 0.02 && v < 0.98 { soft += 1 }
                if v >= 0.98 { inside += 1 }
            }
            let pct = Double(soft) / Double(max(1, subject.values.count)) * 100
            let report = "size=\(subject.width)x\(subject.height) soft=\(soft) (\(String(format: "%.3f", pct))%) opaque=\(inside)"
            Attachment.record(Data(report.utf8), named: "matte_stats.txt")
        }

        let device = MetalContext.shared.device
        try await dump(SingleLayerStrategy(), tag: "single", image: image, device: device)

        // Vision subject lifting is unavailable in the Simulator, so stand in a
        // depth-derived matte. Without it both "layered" runs below quietly fall
        // back to a single layer and the comparison shows nothing.
        let stand = try await VisualSupport.standInMask(for: image)
        if let d = VisualSupport.pngData(
            VisualSupport.grayImage(stand.values, w: stand.width, h: stand.height)) {
            Attachment.record(d, named: "standin_matte.png")
        }

        // Identical scenes apart from the rim treatment, so the ghost-edge fix
        // can be compared directly rather than against a differently tuned run.
        try await dump(LayeredStrategy(decontaminateEdges: false, subjectMaskOverride: stand),
                       tag: "ghosted", image: image, device: device)
        try await dump(LayeredStrategy(subjectMaskOverride: stand),
                       tag: "layered", image: image, device: device)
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
    /// A Vision-shaped matte derived from depth, at the image's own resolution.
    /// Only a stand-in for inspecting the layered path where subject lifting is
    /// unavailable — production still requires a real semantic matte.
    static func standInMask(for image: CGImage) async throws -> SubjectMasker.Mask {
        let raw = try await DepthEstimator.shared.estimate(image)
        let (depth, _) = DepthPostProcess.normalize(raw)
        let threshold = LayeredStrategy.otsuThreshold(depth.values)
        let values = depth.values.map { $0 > threshold ? Float(1) : Float(0) }
        let coarse = SubjectMasker.Mask(width: depth.width, height: depth.height, values: values)
        let scaled = SubjectMasker.resample(coarse, toWidth: image.width, toHeight: image.height)
        // Re-binarize: a real subject matte has a hard contour, and keeping the
        // resample's ramp would make the edge look better than it really is.
        return SubjectMasker.Mask(width: image.width, height: image.height,
                                  values: scaled.values.map { $0 > 0.5 ? Float(1) : Float(0) })
    }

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
