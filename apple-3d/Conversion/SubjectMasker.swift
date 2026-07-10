//
//  SubjectMasker.swift
//  apple-3d
//
//  Lifts the salient foreground subject (person, pet, object) via Vision, so the
//  layered pipeline can separate it from the background. Returns a soft mask in
//  [0, 1] at the input image's resolution.
//

import Vision
import CoreVideo
import CoreGraphics

nonisolated enum SubjectMasker {

    struct Mask: Sendable {
        var width: Int
        var height: Int
        var values: [Float]   // 1 == subject
    }

    static func mask(for image: CGImage) -> Mask? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        guard let observation = request.results?.first,
              !observation.allInstances.isEmpty else { return nil }
        do {
            let buffer = try observation.generateScaledMaskForImage(
                forInstances: observation.allInstances, from: handler)
            return readMask(buffer)
        } catch {
            return nil
        }
    }

    private static func readMask(_ pb: CVPixelBuffer) -> Mask {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        var values = [Float](repeating: 0, count: w * h)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            return Mask(width: w, height: h, values: values)
        }
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes)
            for x in 0..<w {
                if fmt == kCVPixelFormatType_OneComponent32Float {
                    values[y * w + x] = row.advanced(by: x * 4).assumingMemoryBound(to: Float.self).pointee
                } else {
                    values[y * w + x] = Float(row.advanced(by: x).assumingMemoryBound(to: UInt8.self).pointee) / 255
                }
            }
        }
        return Mask(width: w, height: h, values: values)
    }

    /// Bilinearly resamples the mask onto a `dstW × dstH` grid. The old nearest
    /// path was fine for a depth statistic, but it visibly destroyed hair,
    /// fingers, and pet fur when that reduced mask was later enlarged again.
    /// Callers now keep the original-resolution result for rendering and use
    /// this only where a differently sized grid is actually required.
    static func resample(_ mask: Mask, toWidth dstW: Int, toHeight dstH: Int) -> (values: [Float], coverage: Float) {
        guard mask.width > 0, mask.height > 0, dstW > 0, dstH > 0 else {
            return ([], 0)
        }
        var out = [Float](repeating: 0, count: dstW * dstH)
        var covered = 0
        for y in 0..<dstH {
            let sourceY = (Float(y) + 0.5) * Float(mask.height) / Float(dstH) - 0.5
            let y0 = max(0, min(mask.height - 1, Int(floor(sourceY))))
            let y1 = min(mask.height - 1, y0 + 1)
            let fy = min(1, max(0, sourceY - Float(y0)))
            for x in 0..<dstW {
                let sourceX = (Float(x) + 0.5) * Float(mask.width) / Float(dstW) - 0.5
                let x0 = max(0, min(mask.width - 1, Int(floor(sourceX))))
                let x1 = min(mask.width - 1, x0 + 1)
                let fx = min(1, max(0, sourceX - Float(x0)))
                let top = mask.values[y0 * mask.width + x0] * (1 - fx)
                    + mask.values[y0 * mask.width + x1] * fx
                let bottom = mask.values[y1 * mask.width + x0] * (1 - fx)
                    + mask.values[y1 * mask.width + x1] * fx
                let v = min(1, max(0, top * (1 - fy) + bottom * fy))
                out[y * dstW + x] = v
                if v > 0.5 { covered += 1 }
            }
        }
        return (out, Float(covered) / Float(dstW * dstH))
    }
}
