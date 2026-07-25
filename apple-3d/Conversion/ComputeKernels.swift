//
//  ComputeKernels.swift
//  apple-3d
//
//  Thin harness around the DepthKernels.metal compute kernels used by the M2
//  layered pipeline. Everything runs at a single working resolution.
//

import Metal
import Accelerate

nonisolated final class ComputeKernels: @unchecked Sendable {
    let device: MTLDevice
    private let queue: MTLCommandQueue

    private let upsample: MTLComputePipelineState
    private let bilateral: MTLComputePipelineState
    private let fillColor: MTLComputePipelineState
    private let fillScalar: MTLComputePipelineState
    private let boxBlur: MTLComputePipelineState
    private let holeColor: MTLComputePipelineState
    private let holeDisparity: MTLComputePipelineState
    private let foreground: MTLComputePipelineState
    private let dilateHorizontal: MTLComputePipelineState
    private let dilateVertical: MTLComputePipelineState
    private let erodeHorizontal: MTLComputePipelineState
    private let erodeVertical: MTLComputePipelineState
    private let maskBand: MTLComputePipelineState
    private let invert: MTLComputePipelineState
    private let decontaminate: MTLComputePipelineState

    init() throws {
        let dev = MetalContext.shared.device
        let q = MetalContext.shared.commandQueue
        let lib = MetalContext.shared.library
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw ConversionError.textureCreationFailed
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        upsample = try make("upsampleDisparity")
        bilateral = try make("jointBilateralDisparity")
        fillColor = try make("diffusionFillColor")
        fillScalar = try make("diffusionFillScalar")
        boxBlur = try make("boxBlurR")
        holeColor = try make("makeHoleColor")
        holeDisparity = try make("makeHoleDisparity")
        foreground = try make("makeForegroundColor")
        dilateHorizontal = try make("dilateMaskHorizontal")
        dilateVertical = try make("dilateMaskVertical")
        erodeHorizontal = try make("erodeMaskHorizontal")
        erodeVertical = try make("erodeMaskVertical")
        maskBand = try make("innerMaskBand")
        invert = try make("invertMaskR")
        decontaminate = try make("decontaminateForeground")
        device = dev
        queue = q
    }

    // MARK: - Texture helpers

    func texture(width: Int, height: Int, format: MTLPixelFormat, mipmapped: Bool = false) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: mipmapped)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .shared
        return device.makeTexture(descriptor: d)!
    }

    /// Fills levels 1…n after a kernel has written level 0. Needed for any
    /// texture the renderer samples, so minified detail stays anti-aliased.
    private func generateMipmaps(_ texture: MTLTexture) {
        guard texture.mipmapLevelCount > 1,
              let cmd = queue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    /// Uploads a scalar Float map into an r16Float texture.
    func scalarTexture(_ values: [Float], width: Int, height: Int) -> MTLTexture {
        var half = [UInt16](repeating: 0, count: width * height)
        var src = values
        src.withUnsafeMutableBufferPointer { s in
            var sBuf = vImage_Buffer(data: s.baseAddress!, height: 1, width: vImagePixelCount(width * height), rowBytes: width * height * 4)
            half.withUnsafeMutableBufferPointer { h in
                var dBuf = vImage_Buffer(data: h.baseAddress!, height: 1, width: vImagePixelCount(width * height), rowBytes: width * height * 2)
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
        }
        let tex = texture(width: width, height: height, format: .r16Float)
        half.withUnsafeBytes {
            tex.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: width * 2)
        }
        return tex
    }

    // MARK: - Dispatch

    private func encode(_ cmd: MTLCommandBuffer, _ pipeline: MTLComputePipelineState,
                        textures: [MTLTexture], bytes: [(UnsafeRawPointer, Int)] = [],
                        width: Int, height: Int) {
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        for (i, t) in textures.enumerated() { enc.setTexture(t, index: i) }
        for (i, b) in bytes.enumerated() { enc.setBytes(b.0, length: b.1, index: i) }
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let groups = MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    // MARK: - Operations

    func upsampleDisparity(_ low: MTLTexture, width: Int, height: Int) -> MTLTexture {
        let out = texture(width: width, height: height, format: .r16Float)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, upsample, textures: [low, out], width: width, height: height)
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }

    /// Edge-aware sharpening of the disparity, guided by the color image.
    func sharpenDisparity(_ disp: MTLTexture, guide: MTLTexture, iterations: Int, rangeSigma: Float = 0.1) -> MTLTexture {
        let w = disp.width, h = disp.height
        var a = disp
        var b = texture(width: w, height: h, format: .r16Float)
        var sigma = rangeSigma
        let cmd = queue.makeCommandBuffer()!
        for _ in 0..<iterations {
            withUnsafeBytes(of: &sigma) { p in
                encode(cmd, bilateral, textures: [a, guide, b], bytes: [(p.baseAddress!, 4)], width: w, height: h)
            }
            swap(&a, &b)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return a
    }

    func dilateMask(_ mask: MTLTexture, radius: Int) -> MTLTexture {
        let w = mask.width, h = mask.height
        let a = texture(width: w, height: h, format: .r16Float)
        let out = texture(width: w, height: h, format: .r16Float)
        var r = Int32(radius)
        let cmd = queue.makeCommandBuffer()!
        withUnsafeBytes(of: &r) { p in
            encode(cmd, dilateHorizontal, textures: [mask, a], bytes: [(p.baseAddress!, 4)], width: w, height: h)
            encode(cmd, dilateVertical, textures: [a, out], bytes: [(p.baseAddress!, 4)], width: w, height: h)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }

    /// Separable min-filter used to turn a subject matte into just the narrow
    /// internal band that can be exposed by our deliberately small parallax.
    func erodeMask(_ mask: MTLTexture, radius: Int) -> MTLTexture {
        let w = mask.width, h = mask.height
        let a = texture(width: w, height: h, format: .r16Float)
        let out = texture(width: w, height: h, format: .r16Float)
        var r = Int32(radius)
        let cmd = queue.makeCommandBuffer()!
        withUnsafeBytes(of: &r) { p in
            encode(cmd, erodeHorizontal, textures: [mask, a], bytes: [(p.baseAddress!, 4)], width: w, height: h)
            encode(cmd, erodeVertical, textures: [a, out], bytes: [(p.baseAddress!, 4)], width: w, height: h)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }

    /// `mask - eroded(mask)`: pixels inside the subject but within `radius` of
    /// the real background. Only this strip needs a synthetic background fill.
    func disocclusionBand(_ mask: MTLTexture, eroded: MTLTexture) -> MTLTexture {
        let out = texture(width: mask.width, height: mask.height, format: .r16Float)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, maskBand, textures: [mask, eroded, out], width: mask.width, height: mask.height)
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }

    func featherMask(_ mask: MTLTexture, iterations: Int) -> MTLTexture {
        let w = mask.width, h = mask.height
        var a = mask
        var b = texture(width: w, height: h, format: .r16Float)
        let cmd = queue.makeCommandBuffer()!
        for _ in 0..<iterations {
            encode(cmd, boxBlur, textures: [a, b], width: w, height: h)
            swap(&a, &b)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return a
    }

    /// Inpaints `color` where `holeMask` (r16Float, 1 == hole) is set.
    func inpaintColor(_ color: MTLTexture, holeMask: MTLTexture, iterations: Int) -> MTLTexture {
        let w = color.width, h = color.height
        var a = texture(width: w, height: h, format: .rgba8Unorm_srgb)
        var b = texture(width: w, height: h, format: .rgba8Unorm_srgb)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, holeColor, textures: [color, holeMask, a], width: w, height: h)
        for _ in 0..<iterations {
            encode(cmd, fillColor, textures: [a, b], width: w, height: h)
            swap(&a, &b)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return a
    }

    /// Inpaints the disparity behind the subject. Returns rgba16Float where .r
    /// is the filled disparity (the renderer samples .r).
    func inpaintDisparity(_ disp: MTLTexture, holeMask: MTLTexture, iterations: Int) -> MTLTexture {
        let w = disp.width, h = disp.height
        var a = texture(width: w, height: h, format: .rgba16Float)
        var b = texture(width: w, height: h, format: .rgba16Float)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, holeDisparity, textures: [disp, holeMask, a], width: w, height: h)
        for _ in 0..<iterations {
            encode(cmd, fillScalar, textures: [a, b], width: w, height: h)
            swap(&a, &b)
        }
        cmd.commit(); cmd.waitUntilCompleted()
        return a
    }

    func invertMask(_ mask: MTLTexture) -> MTLTexture {
        let out = texture(width: mask.width, height: mask.height, format: .r16Float)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, invert, textures: [mask, out], width: mask.width, height: mask.height)
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }

    /// Recovers the unmixed subject colour at the silhouette so compositing it
    /// over a shifted background leaves no trace of the original background.
    /// `matte` must be the exact alpha the renderer will composite with, and
    /// `background` the inpainted background (any resolution).
    func decontaminateForeground(color: MTLTexture, matte: MTLTexture, background: MTLTexture) -> MTLTexture {
        let w = color.width, h = color.height
        let out = texture(width: w, height: h, format: .rgba8Unorm_srgb, mipmapped: true)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, decontaminate, textures: [color, matte, background, out], width: w, height: h)
        cmd.commit(); cmd.waitUntilCompleted()
        generateMipmaps(out)
        return out
    }

    func makeForegroundColor(_ color: MTLTexture, mask: MTLTexture) -> MTLTexture {
        let w = color.width, h = color.height
        let out = texture(width: w, height: h, format: .rgba8Unorm_srgb)
        let cmd = queue.makeCommandBuffer()!
        encode(cmd, foreground, textures: [color, mask, out], width: w, height: h)
        cmd.commit(); cmd.waitUntilCompleted()
        return out
    }
}
