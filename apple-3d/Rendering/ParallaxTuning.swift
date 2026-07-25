//
//  ParallaxTuning.swift
//  apple-3d
//
//  All the "feel" constants in one place, surfaced live in the debug panel so
//  they can be dialed in against the iOS 26 Photos app on-device. Also defines
//  the GPU uniform struct — its layout MUST stay in sync with the Metal struct
//  in SpatialScene.metal.
//

import simd

nonisolated struct ParallaxTuning: Equatable, Sendable {
    /// World-space z displacement per unit of disparity. Larger = deeper scene.
    /// The layered pipeline sizes its background fill against this, so raising
    /// it without raising `LayeredStrategy.maximumFillRadius` would start
    /// uncovering unfilled pixels.
    var depthScale: Float = 0.28
    /// Max camera translation from center, in world units (~% of plane size).
    /// Still a "diorama" range rather than a free orbit, but wide enough that
    /// the relief reads as depth rather than a subtle shimmer.
    var maxOffset: Float = 0.11
    /// Device tilt angle (radians) that maps to full offset via tanh saturation.
    var maxAngle: Float = 12 * .pi / 180
    /// Exponential smoothing time constant (seconds).
    var smoothingTau: Float = 0.08
    /// Vertical field of view (degrees).
    var fovYDegrees: Float = 40
    /// Floor for the mesh enlargement. `CameraRig` computes the enlargement the
    /// scene's actual depth requires to keep the frame covered and takes
    /// whichever is larger, so this only matters for very flat scenes.
    var overscan: Float = 1.02
    /// Grid resolution (cells per side). 384 → ~443k triangles.
    var gridCells: Int = 384

    /// Fraction of the frame height that the farthest plane can slide relative
    /// to the subject at full tilt, for a subject-to-background disparity gap of
    /// 1 (the widest a normalized depth map can produce).
    ///
    /// This is exactly how much background the layered pipeline has to
    /// synthesize behind the subject: uncover more than this and the move
    /// exposes pixels nothing ever filled. Deriving it here keeps the conversion
    /// and the camera from silently drifting apart when the strength is tuned.
    var maxDisocclusionFraction: Float {
        let distance = 0.5 / tan(fovYDegrees * .pi / 180 * 0.5)
        return maxOffset * depthScale / (distance + depthScale)
    }

    var invertX: Bool = false
    var invertY: Bool = false
    /// Flip near/far. Inverting disparity is equivalent to negating the depth
    /// displacement, so this is a live toggle (no re-conversion needed).
    var invertDepth: Bool = false
}

/// Vertex-shader uniforms. Field order and types MUST match `Uniforms` in
/// SpatialScene.metal exactly (mvp first for 16-byte alignment).
nonisolated struct Uniforms {
    var mvp: simd_float4x4
    var gridVerts: SIMD2<Float>
    var planeHalfSize: SIMD2<Float>
    var depthScale: Float
    var subjectDisparity: Float
    /// x: foreground layer, y: has matte, z: has replacement color,
    /// w: depth flattening. Kept as a SIMD4 so Swift and Metal share a
    /// naturally 16-byte-aligned constant-buffer layout.
    var layerOptions: SIMD4<Float>
}
