//
//  GhostEdgeTests.swift
//  apple-3dTests
//
//  A silhouette pixel of a photo is a mixture of the subject and whatever was
//  behind it: C = a*F + (1-a)*B. Compositing that raw pixel over a background
//  that has since parallaxed away leaves the ORIGINAL background fused to the
//  subject's rim, which slides around with the subject — the ghost outline.
//  These tests pin the unmixing that removes it, on synthetic pixels with a
//  known ground-truth answer.
//

import Testing
import Foundation
import Metal
import simd
@testable import apple_3d

@MainActor
struct GhostEdgeTests {

    /// Ground truth for one half-covered silhouette pixel.
    private static let subject = SIMD3<Float>(0.90, 0.20, 0.20)   // true F
    private static let shotAgainst = SIMD3<Float>(0.20, 0.40, 0.90) // true B
    private static let inpainted = SIMD3<Float>(0.22, 0.42, 0.88)   // our estimate of B
    private static let alpha: Float = 0.5

    @Test func decontaminationRecoversSubjectColourAtTheRim() throws {
        try #require(MetalContext.isSupported)
        let kernels = try ComputeKernels()
        let (w, h) = (16, 16)

        let observed = Self.alpha * Self.subject + (1 - Self.alpha) * Self.shotAgainst
        let color = GhostSupport.srgbTexture(observed, width: w, height: h, device: kernels.device)
        let background = GhostSupport.srgbTexture(Self.inpainted, width: w, height: h, device: kernels.device)
        let matte = kernels.scalarTexture(
            [Float](repeating: Self.alpha, count: w * h), width: w, height: h)

        let out = kernels.decontaminateForeground(color: color, matte: matte, background: background)
        let recovered = GhostSupport.readLinear(out, x: w / 2, y: h / 2)

        // The raw pixel is roughly half background; the unmixed one should sit
        // on the subject's own colour.
        let residual = simd_distance(recovered, Self.subject)
        let rawError = simd_distance(observed, Self.subject)
        #expect(rawError > 0.4, "test setup should start badly contaminated")
        #expect(residual < rawError * 0.35,
                "rim still carries background: residual \(residual) vs raw \(rawError)")
    }

    /// The whole point of the unmixing: once composited back over the same
    /// background, the rim must reproduce the original photo. Any drift here is
    /// exactly what would read as a halo at rest.
    @Test func compositingUnmixedRimReproducesTheOriginalPixel() throws {
        try #require(MetalContext.isSupported)
        let kernels = try ComputeKernels()
        let (w, h) = (16, 16)

        let observed = Self.alpha * Self.subject + (1 - Self.alpha) * Self.shotAgainst
        let color = GhostSupport.srgbTexture(observed, width: w, height: h, device: kernels.device)
        let background = GhostSupport.srgbTexture(Self.inpainted, width: w, height: h, device: kernels.device)
        let matte = kernels.scalarTexture(
            [Float](repeating: Self.alpha, count: w * h), width: w, height: h)

        let out = kernels.decontaminateForeground(color: color, matte: matte, background: background)
        let unmixed = GhostSupport.readLinear(out, x: w / 2, y: h / 2)

        // This is what the fragment shader's source-over blend computes.
        let composited = Self.alpha * unmixed + (1 - Self.alpha) * Self.inpainted
        #expect(simd_distance(composited, observed) < 0.02,
                "composite drifted from the original pixel by \(simd_distance(composited, observed))")
    }

    /// Fully opaque interior must be left strictly alone — the correction is a
    /// rim treatment, not a global colour shift.
    @Test func opaqueInteriorIsUnchanged() throws {
        try #require(MetalContext.isSupported)
        let kernels = try ComputeKernels()
        let (w, h) = (16, 16)

        let interior = SIMD3<Float>(0.62, 0.31, 0.47)
        let color = GhostSupport.srgbTexture(interior, width: w, height: h, device: kernels.device)
        let background = GhostSupport.srgbTexture(
            SIMD3<Float>(0.05, 0.85, 0.15), width: w, height: h, device: kernels.device)
        let matte = kernels.scalarTexture([Float](repeating: 1, count: w * h), width: w, height: h)

        let out = kernels.decontaminateForeground(color: color, matte: matte, background: background)
        let got = GhostSupport.readLinear(out, x: w / 2, y: h / 2)
        #expect(simd_distance(got, interior) < 0.01, "opaque interior shifted to \(got)")
    }

    /// The fill that the rim is unmixed against must not itself be seeded from
    /// subject-tinted pixels, or the ghost simply moves into the background.
    @Test func backgroundFillIgnoresSubjectTintedPixels() throws {
        try #require(MetalContext.isSupported)
        let kernels = try ComputeKernels()
        let (w, h) = (64, 64)

        // Left half is clean background, right half is the subject. The two
        // columns either side of the seam are contaminated blend pixels.
        let clean = SIMD3<Float>(0.15, 0.35, 0.85)
        let subject = SIMD3<Float>(0.95, 0.15, 0.10)
        var pixels = [SIMD3<Float>](repeating: clean, count: w * h)
        var mask = [Float](repeating: 0, count: w * h)
        let seam = w / 2
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                if x >= seam {
                    pixels[i] = subject
                    mask[i] = 1
                } else if x >= seam - 2 {
                    pixels[i] = 0.5 * subject + 0.5 * clean   // spill, matte still ~0
                }
            }
        }

        let color = GhostSupport.srgbTexture(pixels, width: w, height: h, device: kernels.device)
        let maskTex = kernels.scalarTexture(mask, width: w, height: h)
        let hole = kernels.dilateMask(maskTex, radius: 3)
        let filled = kernels.inpaintColor(color, holeMask: hole, iterations: 24)

        // Sample well inside what used to be the subject: it must have taken the
        // clean background's colour, not a subject-tinted average.
        let got = GhostSupport.readLinear(filled, x: seam + 6, y: h / 2)
        #expect(simd_distance(got, clean) < 0.12,
                "fill drifted toward the subject: \(got) vs clean \(clean)")
        #expect(simd_distance(got, subject) > 0.5, "fill picked up subject colour: \(got)")
    }
}

enum GhostSupport {
    static func srgbTexture(_ rgb: SIMD3<Float>, width: Int, height: Int, device: MTLDevice) -> MTLTexture {
        srgbTexture([SIMD3<Float>](repeating: rgb, count: width * height),
                    width: width, height: height, device: device)
    }

    static func srgbTexture(_ rgb: [SIMD3<Float>], width: Int, height: Int, device: MTLDevice) -> MTLTexture {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            bytes[i * 4 + 0] = encode(rgb[i].x)
            bytes[i * 4 + 1] = encode(rgb[i].y)
            bytes[i * 4 + 2] = encode(rgb[i].z)
            bytes[i * 4 + 3] = 255
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb, width: width, height: height, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        bytes.withUnsafeBytes {
            tex.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: width * 4)
        }
        return tex
    }

    /// Reads one texel back as linear RGB (the space the kernels compute in).
    static func readLinear(_ texture: MTLTexture, x: Int, y: Int) -> SIMD3<Float> {
        var bytes = [UInt8](repeating: 0, count: 4)
        bytes.withUnsafeMutableBytes {
            texture.getBytes($0.baseAddress!, bytesPerRow: 4,
                             from: MTLRegionMake2D(x, y, 1, 1), mipmapLevel: 0)
        }
        return SIMD3<Float>(decode(bytes[0]), decode(bytes[1]), decode(bytes[2]))
    }

    private static func encode(_ linear: Float) -> UInt8 {
        let v = min(1, max(0, linear))
        let s = v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055
        return UInt8(min(255, max(0, (s * 255).rounded())))
    }

    private static func decode(_ byte: UInt8) -> Float {
        let s = Float(byte) / 255
        return s <= 0.04045 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4)
    }
}
