//
//  DepthPostProcess.swift
//  apple-3d
//
//  Normalizes a raw depth map into disparity in [0, 1] (1 == nearest), robust
//  to outliers via percentile clipping. Also computes summary stats used by
//  the renderer (subject pivot) and the M2 artifact heuristic (flatness).
//

import Foundation

nonisolated enum DepthPostProcess {

    struct Stats {
        var subjectDisparity: Float   // median — the parallax pivot
        var spread: Float             // p98 - p2 in the raw signal, a flatness measure
    }

    /// Percentile-normalizes `map` to [0, 1]. `invert` flips near/far for models
    /// whose brighter values mean farther.
    static func normalize(_ map: DepthMap,
                          invert: Bool = false,
                          lowPercentile: Float = 0.02,
                          highPercentile: Float = 0.98) -> (DepthMap, Stats) {
        let values = map.values
        let n = values.count
        guard n > 0 else { return (map, Stats(subjectDisparity: 0.5, spread: 0)) }

        // Subsample (≤10k) for percentile/median estimation.
        let stride = max(1, n / 10_000)
        var sample = [Float]()
        sample.reserveCapacity(n / stride + 1)
        var i = 0
        while i < n { sample.append(values[i]); i += stride }
        sample.sort()

        func percentile(_ p: Float) -> Float {
            let idx = min(sample.count - 1, max(0, Int(p * Float(sample.count))))
            return sample[idx]
        }
        let lo = percentile(lowPercentile)
        let hi = percentile(highPercentile)
        let rawSpread = hi - lo
        let range = max(1e-5, rawSpread)

        var out = [Float](repeating: 0, count: n)
        for j in 0..<n {
            var d = (values[j] - lo) / range
            d = min(1, max(0, d))
            if invert { d = 1 - d }
            out[j] = d
        }

        // Median of the (already sorted) sample, mapped through the same transform.
        var med = (sample[sample.count / 2] - lo) / range
        med = min(1, max(0, med))
        if invert { med = 1 - med }

        return (DepthMap(width: map.width, height: map.height, values: out),
                Stats(subjectDisparity: med, spread: rawSpread))
    }
}
