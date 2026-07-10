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

    /// Right-handed look-at.
    static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - center)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return simd_float4x4(columns: (
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        ))
    }

    /// Composes the uniforms for one frame.
    /// - Parameter offset: normalized parallax offset in [-1, 1]^2.
    static func makeUniforms(offset: SIMD2<Float>,
                             drawableAspect: Float,
                             scene: SpatialScene,
                             tuning: ParallaxTuning) -> Uniforms {
        let fovY = tuning.fovYDegrees * .pi / 180
        // Distance so the unit-height plane exactly fills the vertical FOV.
        let distance = 0.5 / tan(fovY * 0.5)

        let eye = SIMD3<Float>(offset.x * tuning.maxOffset,
                               offset.y * tuning.maxOffset,
                               distance)
        let view = lookAt(eye: eye, center: .zero, up: SIMD3<Float>(0, 1, 0))
        let proj = perspective(fovYRadians: fovY, aspect: drawableAspect, near: 0.05, far: 10)
        let mvp = proj * view

        // Fit the whole image inside the frustum (letterboxed on a black field).
        let imageAspect = max(0.01, scene.imageAspect)
        let fit = min(drawableAspect / imageAspect, 1) * tuning.overscan
        let halfSize = SIMD2<Float>(imageAspect * 0.5 * fit, 0.5 * fit)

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
