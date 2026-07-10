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
    // x: foreground, y: has matte, z: has replacement color, w: flattening.
    float4   layerOptions;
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
    // Vision gives us a reliable silhouette but monocular depth is often noisy
    // within faces, hair, and pets. Compress isolated foreground relief toward
    // its pivot to stop those details from shearing while the background keeps
    // its full depth range.
    d = mix(d, u.subjectDisparity, clamp(u.layerOptions.w, 0.0, 1.0));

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
                                texture2d<float, access::sample> colorTex [[texture(0)]],
                                texture2d<float, access::sample> replacementTex [[texture(1)]],
                                texture2d<float, access::sample> matteTex [[texture(2)]]) {
    // Trilinear + anisotropic so the minified high-res photo stays crisp along
    // the surface without aliasing on fine detail. Non-mipmapped inputs
    // (matte, replacement) simply resolve to level 0.
    constexpr sampler smp(filter::linear, mip_filter::linear,
                          max_anisotropy(8), address::clamp_to_edge);
    float4 c = colorTex.sample(smp, in.uv);
    float matte = u.layerOptions.y > 0.5 ? matteTex.sample(smp, in.uv).r : 1.0;

    // Replacement is intentionally restricted to the narrow internal band that
    // can be revealed by the small camera motion. Everywhere else stays on the
    // original high-resolution photo rather than a soft full-frame fill.
    if (u.layerOptions.z > 0.5) {
        float blend = u.layerOptions.y > 0.5 ? smoothstep(0.08, 0.92, matte) : 1.0;
        c.rgb = mix(c.rgb, replacementTex.sample(smp, in.uv).rgb, blend);
    }

    // Foreground alpha comes directly from the high-resolution Vision matte.
    // It is composited as a semantic LDI layer by the renderer, so a noisy
    // inpainted depth value can never punch a hole through the subject.
    if (u.layerOptions.x > 0.5) {
        c.a *= matte;
        if (c.a < 0.01) discard_fragment();
        return c;
    }
    return float4(c.rgb, 1.0);
}
