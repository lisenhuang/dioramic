//
//  MetalContext.swift
//  apple-3d
//
//  Process-wide Metal device, command queue, and shader library. Textures are
//  device-specific, so the pipeline and the renderer MUST share one device —
//  this is that single source.
//

import Metal

nonisolated final class MetalContext: @unchecked Sendable {
    static let isSupported = MTLCreateSystemDefaultDevice() != nil
    static let shared = MetalContext()

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let library: MTLLibrary

    private init() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = try? device.makeDefaultLibrary(bundle: .main) else {
            fatalError("Metal is required but unavailable on this device.")
        }
        self.device = device
        self.commandQueue = queue
        self.library = library
    }
}
