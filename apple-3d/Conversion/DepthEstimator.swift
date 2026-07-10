//
//  DepthEstimator.swift
//  apple-3d
//
//  Wraps Apple's Depth Anything V2 (Small, F16) Core ML model. The model has
//  a flexible input ("shorter side 518, longer side a multiple of 14"), so we
//  drive Core ML directly with an aspect-preserving pixel buffer rather than
//  going through Vision — this avoids the aspect distortion a fixed square
//  input would cause. Output is a grayscale disparity image (larger = nearer).
//
//  An actor so model access is serialized and runs off the main thread.
//

import CoreML
import CoreVideo
import CoreGraphics
import Accelerate

actor DepthEstimator {
    static let shared = DepthEstimator()

    private var model: MLModel?
    private var allowedSizes: [(w: Int, h: Int)] = []
    private let modelName = "DepthAnythingV2SmallF16"
    private let shortSide = 518

    // MARK: - Loading

    private func loadedModel() throws -> MLModel {
        if let model { return model }
        guard let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") else {
            throw ConversionError.modelUnavailable
        }
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        // The simulator's GPU/ANE backend returns zeros for this F16 model; CPU
        // compute is correct there. Real devices use the Neural Engine.
        config.computeUnits = .cpuOnly
        #else
        config.computeUnits = .all          // prefer the Neural Engine
        #endif
        let m = try MLModel(contentsOf: url, configuration: config)

        // The model input is an enumerated set of allowed image sizes; read it so
        // we can feed a size it actually accepts.
        if let constraint = m.modelDescription.inputDescriptionsByName["image"]?.imageConstraint {
            allowedSizes = constraint.sizeConstraint.enumeratedImageSizes
                .map { (Int($0.pixelsWide), Int($0.pixelsHigh)) }
        }
        model = m
        return m
    }

    /// Picks the allowed input size whose aspect ratio best matches the source,
    /// preferring higher resolution on ties. Falls back to a computed
    /// multiple-of-14 size if the model exposes no enumerated set.
    private func inputSize(forWidth width: Int, height: Int) -> (Int, Int) {
        let aspect = Double(width) / Double(max(1, height))
        guard !allowedSizes.isEmpty else { return targetSize(width: width, height: height) }
        let best = allowedSizes.min { lhs, rhs in
            let el = abs(Double(lhs.w) / Double(lhs.h) - aspect)
            let er = abs(Double(rhs.w) / Double(rhs.h) - aspect)
            if abs(el - er) < 1e-4 { return lhs.w * lhs.h > rhs.w * rhs.h }
            return el < er
        }
        return best.map { ($0.w, $0.h) } ?? targetSize(width: width, height: height)
    }

    /// Runs one throwaway prediction so the OS compiles/caches the model for the
    /// Neural Engine before the user's first real conversion (cold load is slow).
    func warmUp() async {
        guard let m = try? loadedModel() else { return }
        let (w, h) = allowedSizes.first ?? (shortSide, shortSide)
        guard let image = Self.blankCGImage(width: w, height: h),
              let provider = try? Self.makeInput(image: image, width: w, height: h) else { return }
        _ = try? await m.prediction(from: provider)
    }

    // MARK: - Inference

    func estimate(_ image: CGImage) throws -> DepthMap {
        let m = try loadedModel()
        let (tw, th) = inputSize(forWidth: image.width, height: image.height)

        func run(_ w: Int, _ h: Int) throws -> DepthMap {
            let input = try Self.makeInput(image: image, width: w, height: h)
            let out = try m.prediction(from: input)

            // The output may be a grayscale image or an MLMultiArray depending on
            // the model build — handle both.
            for name in out.featureNames {
                guard let value = out.featureValue(for: name) else { continue }
                if let pb = value.imageBufferValue {
                    return Self.readGrayscale(pb)
                }
                if let array = value.multiArrayValue {
                    return Self.readMultiArray(array)
                }
            }
            throw ConversionError.depthEstimationFailed("no depth output")
        }

        // The very first Core ML prediction after a cold load can come back all
        // zeros; retry once if the result is degenerate (all values equal).
        func runResilient(_ w: Int, _ h: Int) throws -> DepthMap {
            let first = try run(w, h)
            if let lo = first.values.min(), let hi = first.values.max(), lo == hi {
                return try run(w, h)
            }
            return first
        }

        do {
            return try runResilient(tw, th)
        } catch {
            // Fall back to the largest allowed size (or a square) if the first was rejected.
            let fallback = allowedSizes.max { $0.w * $0.h < $1.w * $1.h }
            return try runResilient(fallback?.w ?? shortSide, fallback?.h ?? shortSide)
        }
    }

    #if DEBUG
    struct Probe {
        var outputName: String
        var isImage: Bool
        var fourCC: UInt32
        var width: Int
        var height: Int
        var nonZeroBytes: Int
        var totalBytes: Int
        var allowedSizes: [(Int, Int)]
        var chosenInput: (Int, Int)
    }

    /// Diagnostic: reports raw output-buffer stats so we can tell a model that
    /// outputs zeros apart from a byte-reading bug.
    func probe(_ image: CGImage) throws -> Probe {
        let m = try loadedModel()
        let (w, h) = inputSize(forWidth: image.width, height: image.height)
        let input = try Self.makeInput(image: image, width: w, height: h)
        let out = try m.prediction(from: input)
        let name = out.featureNames.first ?? "?"
        let value = out.featureValue(for: name)
        if let pb = value?.imageBufferValue {
            let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb)
            let fmt = CVPixelBufferGetPixelFormatType(pb)
            let rowBytes = CVPixelBufferGetBytesPerRow(pb)
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            var nonZero = 0
            let total = rowBytes * bh
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let bytes = base.assumingMemoryBound(to: UInt8.self)
                for i in 0..<total where bytes[i] != 0 { nonZero += 1 }
            }
            return Probe(outputName: name, isImage: true, fourCC: fmt, width: bw, height: bh,
                         nonZeroBytes: nonZero, totalBytes: total,
                         allowedSizes: allowedSizes, chosenInput: (w, h))
        }
        return Probe(outputName: name, isImage: false, fourCC: 0, width: 0, height: 0,
                     nonZeroBytes: 0, totalBytes: 0, allowedSizes: allowedSizes, chosenInput: (w, h))
    }
    #endif

    /// Aspect-preserving target size: shorter side == 518, longer side rounded to
    /// the nearest multiple of 14 (the model's ViT patch size).
    private func targetSize(width: Int, height: Int) -> (Int, Int) {
        func mult14(_ x: Double) -> Int { max(14, Int((x / 14).rounded()) * 14) }
        if width <= height {
            return (shortSide, mult14(Double(shortSide) * Double(height) / Double(width)))
        } else {
            return (mult14(Double(shortSide) * Double(width) / Double(height)), shortSide)
        }
    }

    // MARK: - Input helpers

    /// Builds the model input feature. Core ML resizes the CGImage to (width,
    /// height) and creates a correctly-formatted, IOSurface-backed pixel buffer.
    private static func makeInput(image: CGImage, width: Int, height: Int) throws -> MLDictionaryFeatureProvider {
        let feature = try MLFeatureValue(cgImage: image, pixelsWide: width, pixelsHigh: height,
                                         pixelFormatType: kCVPixelFormatType_32BGRA, options: nil)
        return try MLDictionaryFeatureProvider(dictionary: ["image": feature])
    }

    private static func blankCGImage(width: Int, height: Int) -> CGImage? {
        let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        return ctx?.makeImage()
    }

    /// Reads a single-channel Core ML image output into a Float array.
    private static func readGrayscale(_ pb: CVPixelBuffer) -> DepthMap {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        var values = [Float](repeating: 0, count: w * h)

        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            return DepthMap(width: w, height: h, values: values)
        }

        switch fmt {
        case kCVPixelFormatType_OneComponent16Half:
            var src = vImage_Buffer(data: base, height: vImagePixelCount(h),
                                    width: vImagePixelCount(w), rowBytes: rowBytes)
            values.withUnsafeMutableBytes { dst in
                var dstBuf = vImage_Buffer(data: dst.baseAddress!, height: vImagePixelCount(h),
                                           width: vImagePixelCount(w), rowBytes: w * 4)
                vImageConvert_Planar16FtoPlanarF(&src, &dstBuf, 0)
            }
        case kCVPixelFormatType_OneComponent32Float:
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
                for x in 0..<w { values[y * w + x] = row[x] }
            }
        case kCVPixelFormatType_OneComponent8:
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { values[y * w + x] = Float(row[x]) / 255 }
            }
        default:
            // Unexpected format: read the first byte of each 4-byte pixel as a last resort.
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { values[y * w + x] = Float(row[x * 4]) / 255 }
            }
        }
        return DepthMap(width: w, height: h, values: values)
    }

    /// Reads a depth MLMultiArray (shape […, H, W]) into a DepthMap.
    private static func readMultiArray(_ array: MLMultiArray) -> DepthMap {
        let shape = array.shape.map { $0.intValue }
        let h = shape.count >= 2 ? shape[shape.count - 2] : 1
        let w = shape.count >= 1 ? shape[shape.count - 1] : array.count
        let count = w * h
        var values = [Float](repeating: 0, count: count)

        array.withUnsafeBytes { raw in
            switch array.dataType {
            case .float32:
                let p = raw.bindMemory(to: Float.self)
                for i in 0..<min(count, p.count) { values[i] = p[i] }
            case .float16:
                let p = raw.bindMemory(to: UInt16.self)
                var src = p
                src.withUnsafeBufferPointer { sp in
                    var srcBuf = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: sp.baseAddress!),
                                               height: 1, width: vImagePixelCount(min(count, sp.count)),
                                               rowBytes: min(count, sp.count) * 2)
                    values.withUnsafeMutableBytes { dst in
                        var dstBuf = vImage_Buffer(data: dst.baseAddress!, height: 1,
                                                   width: vImagePixelCount(min(count, sp.count)),
                                                   rowBytes: min(count, sp.count) * 4)
                        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
                    }
                }
            case .double:
                let p = raw.bindMemory(to: Double.self)
                for i in 0..<min(count, p.count) { values[i] = Float(p[i]) }
            default:
                for i in 0..<count { values[i] = array[i].floatValue }
            }
        }
        return DepthMap(width: w, height: h, values: values)
    }
}
