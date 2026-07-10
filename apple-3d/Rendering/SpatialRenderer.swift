//
//  SpatialRenderer.swift
//  apple-3d
//
//  MTKView delegate that draws the displaced-grid scene each frame, pulling the
//  latest parallax offset from the motion controller. Layers are drawn
//  back-to-front (M1 has one; M2 adds an alpha-blended foreground).
//

import MetalKit
import simd

@MainActor
final class SpatialRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    private let queue: MTLCommandQueue

    private var pipeline: MTLRenderPipelineState!
    private var backgroundDepthState: MTLDepthStencilState!
    private var foregroundDepthState: MTLDepthStencilState!
    private var indexBuffer: MTLBuffer!
    private var indexCount = 0
    private var builtGridCells = 0

    private var scene: SpatialScene
    let motion: MotionParallaxController
    var tuning: ParallaxTuning
    private var lastTime = CACurrentMediaTime()

    init(scene: SpatialScene, motion: MotionParallaxController, tuning: ParallaxTuning) {
        self.device = MetalContext.shared.device
        self.queue = MetalContext.shared.commandQueue
        self.scene = scene
        self.motion = motion
        self.tuning = tuning
        super.init()
        buildPipeline()
        buildGrid(cells: tuning.gridCells)
    }

    func updateScene(_ newScene: SpatialScene) { scene = newScene }

    // MARK: - Setup

    private func buildPipeline() {
        let library = MetalContext.shared.library
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "spatialVertex")
        desc.fragmentFunction = library.makeFunction(name: "spatialFragment")
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        desc.colorAttachments[0].isBlendingEnabled = true
        desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        desc.colorAttachments[0].sourceAlphaBlendFactor = .one
        desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        desc.depthAttachmentPixelFormat = .depth32Float
        pipeline = try! device.makeRenderPipelineState(descriptor: desc)

        let background = MTLDepthStencilDescriptor()
        background.depthCompareFunction = .less
        background.isDepthWriteEnabled = true
        backgroundDepthState = device.makeDepthStencilState(descriptor: background)

        // The foreground is an explicit LDI layer, not merely another piece of
        // the same unreliable monocular mesh. Draw it over its inpainted
        // background without changing the depth buffer, otherwise an unresolved
        // background pixel can incorrectly occlude a person's silhouette.
        let foreground = MTLDepthStencilDescriptor()
        foreground.depthCompareFunction = .always
        foreground.isDepthWriteEnabled = false
        foregroundDepthState = device.makeDepthStencilState(descriptor: foreground)
    }

    /// Builds a shared triangle-strip-of-quads index buffer for an N×N cell grid.
    private func buildGrid(cells: Int) {
        let n = max(2, cells)
        let vertsPerRow = n + 1
        var indices = [UInt32]()
        indices.reserveCapacity(n * n * 6)
        for y in 0..<n {
            for x in 0..<n {
                let i0 = UInt32(y * vertsPerRow + x)
                let i1 = UInt32(y * vertsPerRow + x + 1)
                let i2 = UInt32((y + 1) * vertsPerRow + x)
                let i3 = UInt32((y + 1) * vertsPerRow + x + 1)
                indices.append(contentsOf: [i0, i2, i1, i1, i2, i3])
            }
        }
        indexBuffer = device.makeBuffer(bytes: indices,
                                        length: indices.count * MemoryLayout<UInt32>.stride,
                                        options: .storageModeShared)
        indexCount = indices.count
        builtGridCells = n
    }

    // MARK: - MTKViewDelegate

    nonisolated func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    nonisolated func draw(in view: MTKView) {
        // MTKView drives draw(in:) on the main thread.
        MainActor.assumeIsolated { renderFrame(view) }
    }

    private func renderFrame(_ view: MTKView) {
        let now = CACurrentMediaTime()
        let dt = Float(min(0.1, max(0.0001, now - lastTime)))
        lastTime = now
        let offset = motion.currentOffset(dt: dt)

        guard let rpd = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commandBuffer = queue.makeCommandBuffer() else {
            return
        }
        let size = view.drawableSize
        let aspect = size.height > 0 ? Float(size.width / size.height) : 1
        encode(offset: offset, aspect: aspect, passDescriptor: rpd, commandBuffer: commandBuffer)
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    /// Shared encoding for on-screen and offscreen rendering.
    private func encode(offset: SIMD2<Float>,
                        aspect: Float,
                        passDescriptor: MTLRenderPassDescriptor,
                        commandBuffer: MTLCommandBuffer) {
        if builtGridCells != max(2, tuning.gridCells) {
            buildGrid(cells: tuning.gridCells)
        }
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor),
              !scene.layers.isEmpty else {
            return
        }
        let base = CameraRig.makeUniforms(offset: offset,
                                          drawableAspect: aspect,
                                          scene: scene,
                                          tuning: tuning)
        encoder.setRenderPipelineState(pipeline)
        encoder.setCullMode(.none)
        for layer in scene.layers {
            var uniforms = base
            uniforms.layerOptions = SIMD4(
                layer.isForeground ? 1 : 0,
                layer.matte == nil ? 0 : 1,
                layer.replacementColor == nil ? 0 : 1,
                min(1, max(0, layer.depthFlattening)))
            encoder.setDepthStencilState(layer.isForeground ? foregroundDepthState : backgroundDepthState)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
            encoder.setVertexTexture(layer.disparity, index: 0)
            encoder.setFragmentTexture(layer.color, index: 0)
            // Textures are always bound, even when the corresponding option is
            // disabled, so the shader has no undefined resource access path.
            encoder.setFragmentTexture(layer.replacementColor ?? layer.color, index: 1)
            encoder.setFragmentTexture(layer.matte ?? layer.disparity, index: 2)
            encoder.drawIndexedPrimitives(type: .triangle,
                                          indexCount: indexCount,
                                          indexType: .uint32,
                                          indexBuffer: indexBuffer,
                                          indexBufferOffset: 0)
        }
        encoder.endEncoding()
    }

    #if DEBUG
    /// Renders one frame to an offscreen texture (for tests / thumbnails).
    func renderOffscreen(width: Int, height: Int, offset: SIMD2<Float>) -> MTLTexture? {
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private

        guard let color = device.makeTexture(descriptor: colorDesc),
              let depth = device.makeTexture(descriptor: depthDesc),
              let commandBuffer = queue.makeCommandBuffer() else { return nil }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare

        encode(offset: offset, aspect: Float(width) / Float(height),
               passDescriptor: pass, commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return color
    }
    #endif
}
