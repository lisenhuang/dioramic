//
//  CameraRig.swift
//  apple-3d
//
//  Builds the model-view-projection matrix for a virtual camera that orbits a
//  fixed pivot on the subject plane (z = 0). Translating the camera while it
//  keeps looking at the pivot is what produces motion parallax: the subject
//  stays put while foreground and background shift oppositely.
//

import simd

nonisolated enum CameraRig {

    /// Right-handed perspective, Metal NDC depth range [0, 1], looking down -z.
    static func perspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1 / tan(fovYRadians * 0.5)
        let xs = ys / aspect
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * near, 0)
        ))
    }

    /// Off-axis (asymmetric) perspective frustum, RH, Metal NDC depth [0, 1].
    /// Unlike a look-at that rotates toward a pivot, this keeps the image frame
    /// fixed on screen as the eye translates — the "look through a window" effect
    /// that makes the parallax read as depth rather than a tilting card.
    static func frustum(left l: Float, right r: Float, bottom b: Float, top t: Float,
                        near n: Float, far f: Float) -> simd_float4x4 {
        return simd_float4x4(columns: (
            SIMD4<Float>(2 * n / (r - l), 0, 0, 0),
            SIMD4<Float>(0, 2 * n / (t - b), 0, 0),
            SIMD4<Float>((r + l) / (r - l), (t + b) / (t - b), f / (n - f), -1),
            SIMD4<Float>(0, 0, f * n / (n - f), 0)
        ))
    }

    static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1)
        return m
    }

    /// Composes the uniforms for one frame.
    /// - Parameter offset: normalized parallax offset in [-1, 1]^2.
    static func makeUniforms(offset: SIMD2<Float>,
                             drawableAspect: Float,
                             scene: SpatialScene,
                             tuning: ParallaxTuning) -> Uniforms {
        let fovY = tuning.fovYDegrees * .pi / 180
        // Distance so the fixed window (height 1) exactly fills the vertical FOV.
        let distance = 0.5 / tan(fovY * 0.5)
        let near: Float = 0.1, far: Float = 10

        // The window is the full drawable at z = 0 and stays fixed as the eye
        // translates — this is what pins the frame in place.
        let frameHalf = SIMD2<Float>(0.5 * drawableAspect, 0.5)
        let eye = SIMD3<Float>(offset.x * tuning.maxOffset,
                               offset.y * tuning.maxOffset,
                               distance)

        let scale = near / distance
        let proj = frustum(left: (-frameHalf.x - eye.x) * scale,
                           right: (frameHalf.x - eye.x) * scale,
                           bottom: (-frameHalf.y - eye.y) * scale,
                           top: (frameHalf.y - eye.y) * scale,
                           near: near, far: far)
        let mvp = proj * translation(-eye)

        // Fit the whole image inside the fixed frame (letterboxed).
        let imageAspect = max(0.01, scene.imageAspect)
        let fitScale = min(1, drawableAspect / imageAspect)
        let fitted = SIMD2<Float>(imageAspect * 0.5 * fitScale, 0.5 * fitScale)

        // A depth-displaced plane does not keep its outline. Everything behind
        // the pivot is farther from the eye, so it projects *smaller* — the
        // photo's border creeps inward and opens a black gap along the frame,
        // widening as the depth strength goes up. Enlarge the mesh by exactly
        // that worst-case shrink plus its sideways slide at full tilt, rather
        // than guessing with a fixed margin that silently stops being enough.
        let behindPivot = max(0, min(1, scene.subjectDisparity))
            * abs(tuning.depthScale * scene.depthScaleHint)
        let shrink = (distance + behindPivot) / distance
        let slide = tuning.maxOffset * behindPivot / distance
        //
        // Only axes the photo actually fills are held to this. A panorama shown
        // on a tall screen is deliberately letterboxed, and "covering" the frame
        // there would zoom it 2-3x and throw away the composition; its bars are
        // meant to be there.
        var cover: Float = 1
        if fitted.x >= frameHalf.x * 0.9 {
            cover = max(cover, (frameHalf.x * shrink + slide) / fitted.x)
        }
        if fitted.y >= frameHalf.y * 0.9 {
            cover = max(cover, (frameHalf.y * shrink + slide) / fitted.y)
        }
        // Uniform so the photo keeps its aspect ratio; overscan is now just a
        // floor, and the cap keeps a pathological depth map from zooming far in.
        let halfSize = fitted * min(1.45, max(tuning.overscan, cover))

        let verts = Float(tuning.gridCells + 1)
        let depthSign: Float = tuning.invertDepth ? -1 : 1
        return Uniforms(mvp: mvp,
                        gridVerts: SIMD2<Float>(verts, verts),
                        planeHalfSize: halfSize,
                        depthScale: tuning.depthScale * scene.depthScaleHint * depthSign,
                        subjectDisparity: scene.subjectDisparity,
                        layerOptions: .zero)
    }
}
