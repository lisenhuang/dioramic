//
//  MotionParallaxController.swift
//  apple-3d
//
//  Turns device tilt into a smoothed, clamped parallax offset. Uses CoreMotion's
//  pull model (no handler queue): the renderer reads `currentOffset(dt:)` each
//  frame on the main thread. A drag gesture overrides motion (also the Simulator
//  path, since there's no gyroscope there).
//

import CoreMotion
import simd

@MainActor
final class MotionParallaxController {
    private let manager = CMMotionManager()
    private var reference: CMAttitude?
    private var smoothed = SIMD2<Float>(0, 0)
    private var dragOffset: SIMD2<Float>?

    var tuning = ParallaxTuning()

    var isDeviceMotionAvailable: Bool { manager.isDeviceMotionAvailable }

    func start() {
        guard manager.isDeviceMotionAvailable else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 120.0
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical)
        reference = nil
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
    }

    /// Re-establish the neutral pose at the current attitude.
    func recenter() { reference = nil }

    /// Set to a normalized [-1, 1]^2 offset while dragging; nil hands control
    /// back to device motion.
    func setDrag(_ offset: SIMD2<Float>?) { dragOffset = offset }

    /// The current smoothed offset in [-1, 1]^2. Called once per rendered frame.
    func currentOffset(dt: Float) -> SIMD2<Float> {
        let target = rawTarget()
        let alpha = 1 - expf(-dt / max(1e-3, tuning.smoothingTau))
        smoothed += (target - smoothed) * alpha
        return smoothed
    }

    private func rawTarget() -> SIMD2<Float> {
        if let dragOffset { return dragOffset }
        guard let motion = manager.deviceMotion else { return .zero }

        let attitude = motion.attitude.copy() as! CMAttitude
        if reference == nil { reference = motion.attitude.copy() as? CMAttitude }
        if let reference { attitude.multiply(byInverseOf: reference) }

        var rx = Float(attitude.roll)
        var ry = Float(attitude.pitch)
        if tuning.invertX { rx = -rx }
        if tuning.invertY { ry = -ry }

        // tanh gives smooth saturation instead of a hard clamp at the edges.
        return SIMD2<Float>(tanhf(rx / tuning.maxAngle),
                            tanhf(ry / tuning.maxAngle))
    }
}
