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

    static func colorTexture(from image: CGImage, device: MTLDevice) throws -> MTLTexture {
        let loader = MTKTextureLoader(device: device)
        let options: [MTKTextureLoader.Option: Any] = [
            .SRGB: true,
            .textureUsage: MTLTextureUsage.shaderRead.rawValue,
            .textureStorageMode: MTLStorageMode.private.rawValue,
            .generateMipmaps: false,
        ]
        do {
            return try loader.newTexture(cgImage: image, options: options)
        } catch {
            throw ConversionError.textureCreationFailed
        }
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
