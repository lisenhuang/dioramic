//
//  SpatialScene.metal
//  apple-3d
//
//  Displaced-grid renderer. Each grid vertex reads the disparity texture and is
//  pushed along z, turning a flat photo into a relief that parallaxes as the
//  virtual camera moves. Vertex positions are derived from vertex_id — no vertex
//  buffer, just an index buffer.
//

#include <metal_stdlib>
using namespace metal;

// Must match `Uniforms` in ParallaxTuning.swift (same field order & types).
struct Uniforms {
    float4x4 mvp;
    float2   gridVerts;        // (cols, rows) of the vertex lattice
    float2   planeHalfSize;    // half extents of the image plane in world units
    float    depthScale;       // world-z per unit disparity
    float    subjectDisparity; // pivot disparity, pinned to z = 0
    float    isForeground;     // 1 for alpha-masked foreground layers, else 0
};

struct VSOut {
    float4 position [[position]];
    float2 uv;
};

vertex VSOut spatialVertex(uint vid [[vertex_id]],
                           constant Uniforms &u [[buffer(0)]],
                           texture2d<float, access::sample> disparityTex [[texture(0)]]) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);

    uint cols = uint(u.gridVerts.x);
    float2 cell = float2(float(vid % cols), float(vid / cols));
    float2 uv = cell / (u.gridVerts - 1.0);

    float d = disparityTex.sample(smp, uv).r;

    float3 p = float3((uv.x - 0.5) * 2.0 * u.planeHalfSize.x,
                      (0.5 - uv.y) * 2.0 * u.planeHalfSize.y,
                      (d - u.subjectDisparity) * u.depthScale);

    VSOut out;
    out.position = u.mvp * float4(p, 1.0);
    out.uv = uv;
    return out;
}

fragment float4 spatialFragment(VSOut in [[stage_in]],
                                constant Uniforms &u [[buffer(0)]],
                                texture2d<float, access::sample> colorTex [[texture(0)]]) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float4 c = colorTex.sample(smp, in.uv);
    // Foreground layers tear at their (feathered) mask edge; background layers
    // are always opaque so they fill behind the foreground.
    if (u.isForeground > 0.5) {
        if (c.a < 0.01) discard_fragment();
        return c;
    }
    return float4(c.rgb, 1.0);
}
