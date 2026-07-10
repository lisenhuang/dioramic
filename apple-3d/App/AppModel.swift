//
//  AppModel.swift
//  apple-3d
//
//  Top-level state machine: pick a photo, convert it (off the main thread with
//  progress), then view it. MainActor-isolated (drives the UI).
//

import SwiftUI
import PhotosUI
import Metal
import ImageIO

@MainActor
@Observable
final class AppModel {
    enum Phase {
        case idle
        case converting(ConversionProgress)
        case viewing(SpatialScene)
        case failed(String)
    }

    var phase: Phase = .idle
    var strategy: any SceneConversionStrategy = SingleLayerStrategy()

    func reset() { phase = .idle }

    func convert(_ item: PhotosPickerItem) async {
        guard MetalContext.isSupported else {
            phase = .failed(ConversionError.metalUnavailable.localizedDescription)
            return
        }
        phase = .converting(ConversionProgress(stage: .loadingImage, fraction: 0))

        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                phase = .failed(ConversionError.imageLoadFailed.localizedDescription)
                return
            }
            // Decode/downscale off the main thread.
            let decoded = await Task.detached(priority: .userInitiated) {
                AppModel.decodeImage(data)
            }.value
            guard let cgImage = decoded else {
                phase = .failed(ConversionError.imageLoadFailed.localizedDescription)
                return
            }

            let device = MetalContext.shared.device
            let currentStrategy = strategy
            let scene = try await currentStrategy.convert(image: cgImage, device: device) { progress in
                Task { @MainActor [weak self] in
                    guard let self, case .converting = self.phase else { return }
                    self.phase = .converting(progress)
                }
            }
            phase = .viewing(scene)
        } catch {
            let message = (error as? ConversionError)?.localizedDescription ?? error.localizedDescription
            phase = .failed(message)
        }
    }

    /// Orientation-corrected, downscaled decode (≤ 4096 px long edge).
    nonisolated static func decodeImage(_ data: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 4096,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }
}
