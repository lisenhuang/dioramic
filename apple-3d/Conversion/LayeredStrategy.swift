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

    /// Render color and the Vision matte stay detailed enough for a modern
    /// iPhone display. Depth and the small fill operation use `workingLongEdge`
    /// below, so this does not turn every conversion into a 12 MP compute job.
    var displayLongEdge: Int = 3072
    /// Resolution for depth refinement and the narrow disocclusion fill.
    var workingLongEdge: Int = 1536
    /// Upper bound for the inside-subject band that can be revealed by the
    /// camera move. The diffusion fallback is never asked to invent an entire
    /// person-sized background. Sized against `ParallaxTuning.depthScale` and
    /// `maxOffset`: a stronger effect uncovers a wider strip.
    var maximumFillRadius: Int = 34
    /// Unmix the subject's rim colour against the background it will composite
    /// over. Disabled only to A/B the ghost-edge fix in the visual dump.
    var decontaminateEdges: Bool = true
    /// Supplies the subject matte in place of Vision. The Simulator has no
    /// subject lifting, so without this the visual dump silently exercises the
    /// single-layer fallback instead of the layered path it means to inspect.
    var subjectMaskOverride: SubjectMasker.Mask?

    func convert(
        image: CGImage,
        device: MTLDevice,
        progress: @Sendable @escaping (ConversionProgress) -> Void
    ) async throws -> SpatialScene {

        let kernels = try ComputeKernels()
        let display = Self.downscale(image, maxLongEdge: displayLongEdge)
        let work = Self.downscale(display, maxLongEdge: workingLongEdge)
        let W = work.width, H = work.height
        let aspect = Float(display.width) / Float(display.height)

        // 1. Depth.
        progress(ConversionProgress(stage: .estimatingDepth, fraction: 0.12))
        let rawDepth = try await DepthEstimator.shared.estimate(work)
        let (depth, stats) = DepthPostProcess.normalize(rawDepth, invert: invertDepth)
        let depthScaleHint = max(0.05, min(1, stats.spread / 0.2))

        // 2. Keep an unblurred display image for rendering. The lower-resolution
        // color texture only guides depth and supplies the small background fill.
        progress(ConversionProgress(stage: .refiningDepth, fraction: 0.30))
        let displayColor = try TextureFactory.colorTexture(from: display, device: device)
        let workingColor = (display.width == work.width && display.height == work.height)
            ? displayColor
            : try TextureFactory.colorTexture(from: work, device: device, mipmapped: false)
        let dispLow = kernels.scalarTexture(depth.values, width: depth.width, height: depth.height)
        let dispWork = kernels.upsampleDisparity(dispLow, width: W, height: H)
        let dispSharp = kernels.sharpenDisparity(dispWork, guide: workingColor, iterations: 2)

        // 3. Foreground mask. The Vision result is kept at display resolution;
        // only a separate, reduced copy is used to find the subject depth pivot.
        // A depth-only Otsu split is intentionally not used for rendering here:
        // landscapes and screenshots often pass that test yet make a destructive
        // fake foreground layer.
        progress(ConversionProgress(stage: .maskingSubject, fraction: 0.45))
        if let subject = subjectMaskOverride ?? SubjectMasker.mask(for: display) {
            let displayMaskValues = SubjectMasker.resample(
                subject, toWidth: display.width, toHeight: display.height)
            if displayMaskValues.coverage > 0.03, displayMaskValues.coverage < 0.90 {
                let depthMaskValues = SubjectMasker.resample(
                    subject, toWidth: depth.width, toHeight: depth.height).values
                let subjectDisparity = Self.median(of: depth.values, where: depthMaskValues)

                let workMaskValues = SubjectMasker.resample(
                    subject, toWidth: W, toHeight: H).values
                let maskWork = kernels.scalarTexture(workMaskValues, width: W, height: H)
                let maskDisplay = kernels.scalarTexture(
                    displayMaskValues.values, width: display.width, height: display.height)

                // 4. Background fill. The hole is dilated first: pixels just
                // outside the contour still carry blended-in subject colour, and
                // seeding the diffusion from them smears the subject back into
                // the fill — a ghost of the silhouette that reappears the moment
                // the layers separate.
                progress(ConversionProgress(stage: .inpainting, fraction: 0.60))
                let workLong = max(W, H)
                let uncovered = ParallaxTuning().maxDisocclusionFraction * Float(workLong)
                let fillRadius = min(maximumFillRadius, max(12, Int(uncovered.rounded(.up)) + 2))
                let spillRadius = max(2, workLong / 400)
                let fillHole = kernels.dilateMask(maskWork, radius: spillRadius)
                let fillIterations = fillRadius + spillRadius + 2
                let bgColor = kernels.inpaintColor(
                    workingColor, holeMask: fillHole, iterations: fillIterations)
                let bgDisp = kernels.inpaintDisparity(
                    dispSharp, holeMask: fillHole, iterations: fillIterations)

                // The replaceable band runs from just outside the contour (to
                // cover that same spill) to `fillRadius` inside it, which is the
                // most the camera move can uncover.
                let eroded = kernels.erodeMask(maskWork, radius: fillRadius)
                let revealBand = kernels.disocclusionBand(fillHole, eroded: eroded)

                // 5. Push the subject's own depth a few pixels past its contour
                // so the soft rim travels rigidly with the subject instead of
                // sliding down to background depth mid-edge, which reads as a
                // doubled outline.
                let edgeRadius = max(4, workLong / 256)
                let fgDisp = kernels.inpaintDisparity(
                    dispSharp, holeMask: kernels.invertMask(maskWork), iterations: edgeRadius)

                // 6. Edge treatment, in the order compositors use: choke, feather,
                // unmix.
                //
                // Vision's contour is close but essentially binary, and it tends
                // to enclose a thin ring of the background. Because that ring is
                // opaque in the matte it rides along with the subject as a hard
                // outline — the ghost. Choking pulls the contour inside it; the
                // feather then removes the resulting stair-step *and* creates the
                // partial-coverage band that the unmixing needs to work on.
                progress(ConversionProgress(stage: .buildingTextures, fraction: 0.85))
                let displayLong = max(display.width, display.height)
                let chokeRadius = max(1, displayLong / 1400)
                let choked = kernels.erodeMask(maskDisplay, radius: chokeRadius)
                let fgMask = kernels.featherMask(choked, iterations: 2)
                let fgColor = decontaminateEdges
                    ? kernels.decontaminateForeground(
                        color: displayColor, matte: fgMask, background: bgColor)
                    : displayColor

                progress(ConversionProgress(stage: .buildingTextures, fraction: 1.0))
                let layers = [
                    SceneLayer(color: displayColor, disparity: bgDisp, isForeground: false,
                               matte: revealBand, replacementColor: bgColor),
                    SceneLayer(color: fgColor, disparity: fgDisp, isForeground: true,
                               matte: fgMask, depthFlattening: 0.25),
                ]
                return SpatialScene(layers: layers, imageAspect: aspect,
                                    subjectDisparity: subjectDisparity,
                                    depthScaleHint: depthScaleHint)
            }
        }

        // No credible semantic subject: retain the detailed color image and use
        // a gentler single layer rather than fabricating a foreground from an
        // arbitrary bimodal depth histogram.
        progress(ConversionProgress(stage: .buildingTextures, fraction: 1.0))
        let layer = SceneLayer(color: displayColor, disparity: dispSharp, isForeground: false)
        return SpatialScene(layers: [layer], imageAspect: aspect,
                            subjectDisparity: stats.subjectDisparity,
                            depthScaleHint: max(0.02, depthScaleHint * 0.55))
    }

    // MARK: - Masking

    /// Diagnostic helper used by the visual dump. Production conversion above
    /// deliberately does not use the Otsu fallback: a semantic Vision matte is
    /// required before making a separate foreground LDI layer.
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
