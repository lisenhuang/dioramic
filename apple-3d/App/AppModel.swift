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

    enum Quality: String, CaseIterable { case layered = "3D+", single = "Flat" }

    var phase: Phase = .idle
    var quality: Quality = .layered
    private var sourceImage: CGImage?

    private func strategy(for quality: Quality) -> any SceneConversionStrategy {
        switch quality {
        case .layered: return LayeredStrategy()
        case .single:  return SingleLayerStrategy()
        }
    }

    func reset() {
        phase = .idle
        sourceImage = nil
    }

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
            let decoded = await Task.detached(priority: .userInitiated) {
                AppModel.decodeImage(data)
            }.value
            guard let cgImage = decoded else {
                phase = .failed(ConversionError.imageLoadFailed.localizedDescription)
                return
            }
            sourceImage = cgImage
            await runConversion(cgImage)
        } catch {
            phase = .failed((error as? ConversionError)?.localizedDescription ?? error.localizedDescription)
        }
    }

    /// Re-runs the current source image with a different quality mode (live A/B).
    func reconvert(quality newQuality: Quality) async {
        guard newQuality != quality, let cgImage = sourceImage else { return }
        quality = newQuality
        await runConversion(cgImage)
    }

    private func runConversion(_ cgImage: CGImage) async {
        phase = .converting(ConversionProgress(stage: .loadingImage, fraction: 0))
        do {
            let scene = try await strategy(for: quality).convert(
                image: cgImage, device: MetalContext.shared.device
            ) { progress in
                Task { @MainActor [weak self] in
                    guard let self, case .converting = self.phase else { return }
                    self.phase = .converting(progress)
                }
            }
            phase = .viewing(scene)
        } catch {
            phase = .failed((error as? ConversionError)?.localizedDescription ?? error.localizedDescription)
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
