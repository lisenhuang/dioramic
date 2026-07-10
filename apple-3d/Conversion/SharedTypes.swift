//
//  SharedTypes.swift
//  apple-3d
//
//  Core value types shared across the conversion pipeline and the renderer.
//  These cross isolation domains (the pipeline runs off the main actor, the
//  renderer consumes results on the main actor), so they are `nonisolated`
//  despite the project's MainActor-by-default setting.
//

import Metal
import CoreGraphics

/// A normalized disparity map. Values are in [0, 1] after post-processing,
/// where 1 == nearest to camera and 0 == farthest. Row-major.
nonisolated struct DepthMap: Sendable {
    var width: Int
    var height: Int
    var values: [Float]

    func value(x: Int, y: Int) -> Float {
        values[y * width + x]
    }
}

/// One renderable layer of a spatial scene: a color image plus the disparity
/// used to displace it in depth. M1 produces a single background layer;
/// M2 adds an alpha-masked foreground layer on top.
nonisolated struct SceneLayer: @unchecked Sendable {
    /// sRGB photo color. Foreground alpha is supplied separately by `matte`.
    var color: MTLTexture
    /// `r16Float`, sampled with linear filtering (free bilinear upsample).
    var disparity: MTLTexture
    /// Optional soft alpha matte. Foreground layers use it to preserve the
    /// high-resolution Vision contour instead of baking a low-resolution alpha
    /// into `color`. Background layers use it to identify pixels that should be
    /// replaced by `replacementColor`.
    var matte: MTLTexture?
    /// Optional inpainted replacement sampled wherever `matte` is present.
    /// Keeping this separate lets the normal image remain sharp outside the
    /// small disocclusion band, even when the fill was generated at a lower
    /// working resolution.
    var replacementColor: MTLTexture?
    var isForeground: Bool
    /// Pulls a layer's inferred relief toward the subject pivot. This suppresses
    /// noisy depth wrinkles on an alpha-isolated subject without flattening the
    /// rest of the photo.
    var depthFlattening: Float

    init(color: MTLTexture,
         disparity: MTLTexture,
         isForeground: Bool,
         matte: MTLTexture? = nil,
         replacementColor: MTLTexture? = nil,
         depthFlattening: Float = 0) {
        self.color = color
        self.disparity = disparity
        self.matte = matte
        self.replacementColor = replacementColor
        self.isForeground = isForeground
        self.depthFlattening = depthFlattening
    }
}

/// The finished conversion result handed to the renderer. Immutable after
/// creation; MTLTexture is not Sendable, hence `@unchecked`.
nonisolated struct SpatialScene: @unchecked Sendable {
    /// Back-to-front. M1 == `[background]`.
    var layers: [SceneLayer]
    /// width / height of the source image.
    var imageAspect: Float
    /// Disparity of the subject plane (the parallax pivot), in [0, 1].
    var subjectDisparity: Float
    /// Multiplier applied to the depth displacement. Reduced for flat scenes
    /// (screenshots, documents) by the M2 artifact heuristic. Default 1.
    var depthScaleHint: Float = 1

    var backgroundLayer: SceneLayer? { layers.first }
}

/// Stages of the conversion, in order. Used for progress reporting.
nonisolated enum ConversionStage: String, Sendable {
    case loadingImage    = "Loading photo"
    case estimatingDepth = "Estimating depth"
    case refiningDepth   = "Refining edges"
    case maskingSubject  = "Finding subject"
    case inpainting      = "Filling background"
    case buildingTextures = "Building scene"
}

nonisolated struct ConversionProgress: Sendable {
    var stage: ConversionStage
    /// Overall completion in [0, 1].
    var fraction: Double
}

nonisolated enum ConversionError: LocalizedError {
    case imageLoadFailed
    case modelUnavailable
    case depthEstimationFailed(String)
    case metalUnavailable
    case textureCreationFailed
    case inpaintFailed

    var errorDescription: String? {
        switch self {
        case .imageLoadFailed:            return "Couldn't read that photo."
        case .modelUnavailable:           return "The depth model isn't available on this device."
        case .depthEstimationFailed(let m): return "Depth estimation failed: \(m)"
        case .metalUnavailable:           return "This device doesn't support Metal."
        case .textureCreationFailed:      return "Couldn't build the 3D scene."
        case .inpaintFailed:              return "Background fill failed."
        }
    }
}
