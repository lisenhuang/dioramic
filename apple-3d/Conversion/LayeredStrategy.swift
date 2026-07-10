//
//  LayeredStrategy.swift
//  apple-3d
//
//  M2 pipeline. Splits the photo into a foreground subject layer and an
//  inpainted background layer so tilting reveals filled-in background behind the
//  subject instead of stretching it (the M1 rubber-sheet artifact). Falls back
//  to a single layer when no clear subject is found.
//

import Metal
import CoreGraphics

nonisolated struct LayeredStrategy: SceneConversionStrategy {
    var displayName: String { "Layered" }
    var invertDepth: Bool = false

    /// Working resolution (long edge) for the whole pipeline.
    var workingLongEdge: Int = 2048
    /// Diffusion-fill passes — sets the width of the revealed background band.
    var inpaintIterations: Int = 72

    func convert(
        image: CGImage,
        device: MTLDevice,
        progress: @Sendable @escaping (ConversionProgress) -> Void
    ) async throws -> SpatialScene {

        let kernels = try ComputeKernels()
        let work = Self.downscale(image, maxLongEdge: workingLongEdge)
        let W = work.width, H = work.height
        let aspect = Float(image.width) / Float(image.height)

        // 1. Depth.
        progress(ConversionProgress(stage: .estimatingDepth, fraction: 0.12))
        let rawDepth = try await DepthEstimator.shared.estimate(work)
        let (depth, stats) = DepthPostProcess.normalize(rawDepth, invert: invertDepth)
        let depthScaleHint = max(0.05, min(1, stats.spread / 0.2))

        // 2. Color + refined disparity at working resolution.
        progress(ConversionProgress(stage: .refiningDepth, fraction: 0.30))
        let color = try TextureFactory.colorTexture(from: work, device: device)
        let dispLow = kernels.scalarTexture(depth.values, width: depth.width, height: depth.height)
        let dispWork = kernels.upsampleDisparity(dispLow, width: W, height: H)
        let dispSharp = kernels.sharpenDisparity(dispWork, guide: color, iterations: 2)

        // 3. Foreground mask — Vision subject lifting, with a depth-threshold
        //    fallback (Vision subject lifting is unavailable on the Simulator and
        //    on scenes with no salient subject).
        progress(ConversionProgress(stage: .maskingSubject, fraction: 0.45))
        let maskLowValues = Self.foregroundMask(image: work, depth: depth)

        if let maskLowValues {
            let subjectDisparity = Self.median(of: depth.values, where: maskLowValues)

            // Upload the low-res mask and upsample to working resolution.
            let maskLow = kernels.scalarTexture(maskLowValues, width: depth.width, height: depth.height)
            let maskWork = kernels.upsampleDisparity(maskLow, width: W, height: H)

            // 4. Inpaint the background behind a dilated subject hole.
            progress(ConversionProgress(stage: .inpainting, fraction: 0.60))
            let holeMask = kernels.dilateMask(maskWork, radius: max(2, W / 120))
            let bgColor = kernels.inpaintColor(color, holeMask: holeMask, iterations: inpaintIterations)
            let bgDisp = kernels.inpaintDisparity(dispSharp, holeMask: holeMask, iterations: inpaintIterations)

            // 5. Foreground layer with a feathered alpha edge.
            progress(ConversionProgress(stage: .buildingTextures, fraction: 0.85))
            let fgMask = kernels.featherMask(maskWork, iterations: 2)
            let fgColor = kernels.makeForegroundColor(color, mask: fgMask)

            progress(ConversionProgress(stage: .buildingTextures, fraction: 1.0))
            let layers = [
                SceneLayer(color: bgColor, disparity: bgDisp, isForeground: false),
                SceneLayer(color: fgColor, disparity: dispSharp, isForeground: true),
            ]
            return SpatialScene(layers: layers, imageAspect: aspect,
                                subjectDisparity: subjectDisparity, depthScaleHint: depthScaleHint)
        }

        // Fallback: single layer (still benefits from the sharpened depth).
        progress(ConversionProgress(stage: .buildingTextures, fraction: 1.0))
        let layer = SceneLayer(color: color, disparity: dispSharp, isForeground: false)
        return SpatialScene(layers: [layer], imageAspect: aspect,
                            subjectDisparity: stats.subjectDisparity, depthScaleHint: depthScaleHint)
    }

    // MARK: - Masking

    /// Returns a foreground mask (1 == subject) at the depth map's resolution, or
    /// nil if no usable foreground/background split exists. Prefers Vision subject
    /// lifting; falls back to an Otsu depth threshold.
    static func foregroundMask(image: CGImage, depth: DepthMap) -> [Float]? {
        if let subject = SubjectMasker.mask(for: image) {
            let sampled = SubjectMasker.resample(subject, toWidth: depth.width, toHeight: depth.height)
            if sampled.coverage > 0.03, sampled.coverage < 0.90 {
                return sampled.values
            }
        }
        // Depth-threshold fallback: nearest cluster = foreground.
        let t = otsuThreshold(depth.values)
        var mask = [Float](repeating: 0, count: depth.values.count)
        var covered = 0
        for i in 0..<depth.values.count where depth.values[i] > t {
            mask[i] = 1
            covered += 1
        }
        let coverage = Float(covered) / Float(depth.values.count)
        return (coverage > 0.05 && coverage < 0.85) ? mask : nil
    }

    /// Otsu's method on a [0, 1] signal — the threshold that best separates the
    /// disparity histogram into near and far clusters.
    static func otsuThreshold(_ values: [Float], bins: Int = 64) -> Float {
        var hist = [Int](repeating: 0, count: bins)
        for v in values {
            let b = min(bins - 1, max(0, Int(v * Float(bins))))
            hist[b] += 1
        }
        let total = values.count
        var sum: Float = 0
        for i in 0..<bins { sum += Float(i) * Float(hist[i]) }
        var sumB: Float = 0, wB = 0, maxVar: Float = -1, thresh = bins / 2
        for i in 0..<bins {
            wB += hist[i]
            if wB == 0 { continue }
            let wF = total - wB
            if wF == 0 { break }
            sumB += Float(i) * Float(hist[i])
            let mB = sumB / Float(wB)
            let mF = (sum - sumB) / Float(wF)
            let between = Float(wB) * Float(wF) * (mB - mF) * (mB - mF)
            if between > maxVar { maxVar = between; thresh = i }
        }
        return (Float(thresh) + 0.5) / Float(bins)
    }

    // MARK: - Helpers

    static func median(of values: [Float], where mask: [Float]) -> Float {
        var subset = [Float]()
        subset.reserveCapacity(values.count / 4)
        for i in 0..<min(values.count, mask.count) where mask[i] > 0.5 {
            subset.append(values[i])
        }
        guard !subset.isEmpty else { return 0.5 }
        subset.sort()
        return subset[subset.count / 2]
    }

    static func downscale(_ image: CGImage, maxLongEdge: Int) -> CGImage {
        let longEdge = max(image.width, image.height)
        guard longEdge > maxLongEdge else { return image }
        let scale = Double(maxLongEdge) / Double(longEdge)
        let w = Int((Double(image.width) * scale).rounded())
        let h = Int((Double(image.height) * scale).rounded())
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return image }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage() ?? image
    }
}
