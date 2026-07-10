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

    /// Nearest-samples the mask onto a `dstW × dstH` grid and returns the mean
    /// coverage plus the sampled values (used to align with the low-res depth).
    static func resample(_ mask: Mask, toWidth dstW: Int, toHeight dstH: Int) -> (values: [Float], coverage: Float) {
        var out = [Float](repeating: 0, count: dstW * dstH)
        var covered = 0
        for y in 0..<dstH {
            let sy = min(mask.height - 1, y * mask.height / dstH)
            for x in 0..<dstW {
                let sx = min(mask.width - 1, x * mask.width / dstW)
                let v = mask.values[sy * mask.width + sx]
                out[y * dstW + x] = v
                if v > 0.5 { covered += 1 }
            }
        }
        return (out, Float(covered) / Float(dstW * dstH))
    }
}
