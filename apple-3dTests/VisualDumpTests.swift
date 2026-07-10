//
//  VisualDumpTests.swift
//  apple-3dTests
//
//  Not a pass/fail test — runs a real photo through the pipeline and attaches
//  PNGs (depth map + rendered viewpoints) to the test result so the output can
//  be inspected visually. Run explicitly:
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

    @Test func dumpRenderedViewpoints() async throws {
        try #require(MetalContext.isSupported)

        // A real photo with genuine depth (macOS default wallpaper), with a
        // synthetic fallback if the host path isn't readable.
        let image = VisualSupport.loadHostImage("/System/Library/CoreServices/DefaultDesktop.heic")
            ?? TestSupport.makeImage(width: 1024, height: 768)

        // Attach the source so the render can be compared against it.
        if let srcData = VisualSupport.pngData(image) {
            Attachment.record(srcData, named: "source.png")
        }

        let scene = try await SingleLayerStrategy().convert(
            image: image, device: MetalContext.shared.device) { _ in }

        let renderer = SpatialRenderer(scene: scene, motion: MotionParallaxController(), tuning: ParallaxTuning())
        for (name, offset) in [("left", SIMD2<Float>(-1, 0)),
                               ("center", SIMD2<Float>(0, 0)),
                               ("right", SIMD2<Float>(1, 0))] {
            let tex = try #require(renderer.renderOffscreen(width: 900, height: 1200, offset: offset))
            let data = try #require(VisualSupport.pngData(VisualSupport.bgraImage(tex)))
            Attachment.record(data, named: "render_\(name).png")
        }

        if let layer = scene.backgroundLayer {
            let data = try #require(VisualSupport.pngData(VisualSupport.r16GrayImage(layer.disparity)))
            Attachment.record(data, named: "depth.png")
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

    static func r16GrayImage(_ texture: MTLTexture) -> CGImage {
        let w = texture.width, h = texture.height
        var half = [UInt16](repeating: 0, count: w * h)
        half.withUnsafeMutableBytes {
            texture.getBytes($0.baseAddress!, bytesPerRow: w * 2,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        var gray = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            gray[i] = UInt8(max(0, min(255, Float(Float16(bitPattern: half[i])) * 255)))
        }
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
