//
//  TextureFactory.swift
//  apple-3d
//
//  Builds the Metal textures the renderer samples: a full-resolution sRGB color
//  texture and an r16Float disparity texture (linear-sampled, so the vertex
//  shader gets a free bilinear upsample of the low-res depth map).
//

import MetalKit
import Accelerate

nonisolated enum TextureFactory {

    /// Decodes into a canonical RGBA8/sRGB buffer and uploads explicitly, so the
    /// channel order is identical regardless of the source image's byte order
    /// (MTKTextureLoader can otherwise produce R/B-swapped textures).
    ///
    /// - Parameter mipmapped: generate a mip chain. The display color is shown
    ///   minified (a ~2–3k photo on a smaller drawable), so mips + anisotropic
    ///   sampling are what keep fine detail — hair, fabric weave — from aliasing
    ///   and shimmering as the scene moves. Textures only read by compute at
    ///   level 0 pass `false`.
    static func colorTexture(from image: CGImage, device: MTLDevice, mipmapped: Bool = true) throws -> MTLTexture {
        let w = image.width, h = image.height
        let bytesPerRow = w * 4
        var data = [UInt8](repeating: 0, count: bytesPerRow * h)
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: &data, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: bytesPerRow, space: cs,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                    | CGBitmapInfo.byteOrder32Big.rawValue) else {   // R,G,B,A in memory
            throw ConversionError.textureCreationFailed
        }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb, width: w, height: h, mipmapped: mipmapped)
        desc.usage = .shaderRead
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw ConversionError.textureCreationFailed
        }
        data.withUnsafeBytes {
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: bytesPerRow)
        }
        if mipmapped, tex.mipmapLevelCount > 1,
           let cb = MetalContext.shared.commandQueue.makeCommandBuffer(),
           let blit = cb.makeBlitCommandEncoder() {
            blit.generateMipmaps(for: tex)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        }
        return tex
    }

    static func disparityTexture(from map: DepthMap, device: MTLDevice) throws -> MTLTexture {
        let count = map.width * map.height
        guard count > 0 else { throw ConversionError.textureCreationFailed }

        // Convert the Float disparity to Float16 for a compact GPU texture.
        var half = [UInt16](repeating: 0, count: count)
        var src = map.values
        src.withUnsafeMutableBufferPointer { s in
            var srcBuf = vImage_Buffer(data: s.baseAddress!, height: 1,
                                       width: vImagePixelCount(count), rowBytes: count * 4)
            half.withUnsafeMutableBufferPointer { h in
                var dstBuf = vImage_Buffer(data: h.baseAddress!, height: 1,
                                           width: vImagePixelCount(count), rowBytes: count * 2)
                vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
            }
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: map.width, height: map.height, mipmapped: false)
        desc.usage = .shaderRead
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw ConversionError.textureCreationFailed
        }
        half.withUnsafeBytes { ptr in
            tex.replace(region: MTLRegionMake2D(0, 0, map.width, map.height),
                        mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: map.width * 2)
        }
        return tex
    }
}
