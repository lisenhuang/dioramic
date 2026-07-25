//
//  DepthKernels.metal
//  apple-3d
//
//  Compute kernels for the M2 layered pipeline: upsample/sharpen the depth map,
//  feather the subject mask, and inpaint (diffusion-fill) the background color
//  and depth behind the subject so tilting reveals plausible background instead
//  of stretching the foreground.
//

#include <metal_stdlib>
using namespace metal;

// Bilinear upsample of the low-res disparity to the working resolution.
kernel void upsampleDisparity(texture2d<float, access::sample> lowDisp [[texture(0)]],
                              texture2d<float, access::write> outDisp [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint w = outDisp.get_width(), h = outDisp.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    outDisp.write(float4(lowDisp.sample(s, uv).r), gid);
}

// Joint-bilateral filter: smooth disparity while preserving edges that align
// with color edges in the guide image. Sharpens the fuzzy depth boundary.
kernel void jointBilateralDisparity(texture2d<float, access::read> dispIn [[texture(0)]],
                                    texture2d<float, access::read> guide [[texture(1)]],
                                    texture2d<float, access::write> dispOut [[texture(2)]],
                                    constant float &rangeSigma [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    uint w = dispIn.get_width(), h = dispIn.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float3 gc = guide.read(gid).rgb;
    float centerD = dispIn.read(gid).r;
    const int R = 3;
    const float spatialSigma = 2.0;
    float sumW = 0, sumD = 0;
    for (int dy = -R; dy <= R; dy++) {
        for (int dx = -R; dx <= R; dx++) {
            int2 p = int2(gid) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            float3 nc = guide.read(uint2(p)).rgb;
            float nd = dispIn.read(uint2(p)).r;
            float spatial = exp(-float(dx * dx + dy * dy) / (2.0 * spatialSigma * spatialSigma));
            float cdiff = distance(gc, nc);
            float range = exp(-(cdiff * cdiff) / (2.0 * rangeSigma * rangeSigma));
            float wgt = spatial * range;
            sumW += wgt;
            sumD += wgt * nd;
        }
    }
    dispOut.write(float4(sumW > 0 ? sumD / sumW : centerD), gid);
}

// One diffusion-fill pass over RGBA color, where alpha < 0.5 marks a hole.
// Hole pixels adopt the weighted average of their known neighbours; the filled
// region grows inward one ring per pass.
kernel void diffusionFillColor(texture2d<float, access::read> src [[texture(0)]],
                               texture2d<float, access::write> dst [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float4 c = src.read(gid);
    if (c.a >= 0.5) { dst.write(c, gid); return; }        // known: passthrough

    float3 sum = 0;
    float wsum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(gid) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            float4 nc = src.read(uint2(p));
            if (nc.a >= 0.5) {
                float wt = (dx == 0 || dy == 0) ? 1.0 : 0.7071;
                sum += nc.rgb * wt;
                wsum += wt;
            }
        }
    }
    dst.write(wsum > 0 ? float4(sum / wsum, 1.0) : c, gid);
}

// Same diffusion fill for a scalar packed as (R = value, A = validity).
kernel void diffusionFillScalar(texture2d<float, access::read> src [[texture(0)]],
                                texture2d<float, access::write> dst [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float4 c = src.read(gid);
    if (c.a >= 0.5) { dst.write(c, gid); return; }

    float sum = 0, wsum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(gid) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            float4 nc = src.read(uint2(p));
            if (nc.a >= 0.5) {
                float wt = (dx == 0 || dy == 0) ? 1.0 : 0.7071;
                sum += nc.r * wt;
                wsum += wt;
            }
        }
    }
    dst.write(wsum > 0 ? float4(sum / wsum, 0, 0, 1.0) : c, gid);
}

// 3x3 box blur of a single-channel (R) texture — used to feather the mask.
kernel void boxBlurR(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float sum = 0, n = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 p = int2(gid) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            sum += src.read(uint2(p)).r;
            n += 1;
        }
    }
    dst.write(float4(n > 0 ? sum / n : 0), gid);
}

// Builds the background-fill init: RGB from the color image, alpha = 0 inside
// the (dilated) subject hole so those pixels get inpainted.
kernel void makeHoleColor(texture2d<float, access::read> color [[texture(0)]],
                          texture2d<float, access::read> holeMask [[texture(1)]],
                          texture2d<float, access::write> dst [[texture(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint w = color.get_width(), h = color.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float hole = holeMask.read(gid).r;             // 1 == subject region to remove
    float3 rgb = color.read(gid).rgb;
    dst.write(float4(rgb, hole > 0.5 ? 0.0 : 1.0), gid);
}

// Builds the background-disparity fill init: (R = disparity, A = validity).
kernel void makeHoleDisparity(texture2d<float, access::read> disp [[texture(0)]],
                              texture2d<float, access::read> holeMask [[texture(1)]],
                              texture2d<float, access::write> dst [[texture(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint w = disp.get_width(), h = disp.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float hole = holeMask.read(gid).r;
    float d = disp.read(gid).r;
    dst.write(float4(d, 0, 0, hole > 0.5 ? 0.0 : 1.0), gid);
}

// Foreground layer color: RGB from the image, straight alpha = feathered mask.
kernel void makeForegroundColor(texture2d<float, access::read> color [[texture(0)]],
                                texture2d<float, access::read> mask [[texture(1)]],
                                texture2d<float, access::write> dst [[texture(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint w = color.get_width(), h = color.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float3 rgb = color.read(gid).rgb;
    float a = mask.read(gid).r;
    dst.write(float4(rgb, a), gid);
}

// Separable morphology avoids the old O(radius^2) full-frame dilation. At a
// 2K working image a 17px radius used to make more than a billion texture
// reads; two 1D passes give exactly the same square footprint at O(radius).
kernel void dilateMaskHorizontal(texture2d<float, access::read> src [[texture(0)]],
                                 texture2d<float, access::write> dst [[texture(1)]],
                                 constant int &radius [[buffer(0)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float m = 0;
    for (int dx = -radius; dx <= radius; dx++) {
        int x = int(gid.x) + dx;
        if (x >= 0 && x < int(w)) m = max(m, src.read(uint2(x, gid.y)).r);
    }
    dst.write(float4(m), gid);
}

kernel void dilateMaskVertical(texture2d<float, access::read> src [[texture(0)]],
                               texture2d<float, access::write> dst [[texture(1)]],
                               constant int &radius [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float m = 0;
    for (int dy = -radius; dy <= radius; dy++) {
        int y = int(gid.y) + dy;
        if (y >= 0 && y < int(h)) m = max(m, src.read(uint2(gid.x, y)).r);
    }
    dst.write(float4(m), gid);
}

kernel void erodeMaskHorizontal(texture2d<float, access::read> src [[texture(0)]],
                                texture2d<float, access::write> dst [[texture(1)]],
                                constant int &radius [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float m = 1;
    for (int dx = -radius; dx <= radius; dx++) {
        int x = int(gid.x) + dx;
        // Outside the source is background, so edge-touching subjects erode
        // correctly instead of retaining an unfillable boundary.
        m = x >= 0 && x < int(w) ? min(m, src.read(uint2(x, gid.y)).r) : 0;
    }
    dst.write(float4(m), gid);
}

kernel void erodeMaskVertical(texture2d<float, access::read> src [[texture(0)]],
                              texture2d<float, access::write> dst [[texture(1)]],
                              constant int &radius [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float m = 1;
    for (int dy = -radius; dy <= radius; dy++) {
        int y = int(gid.y) + dy;
        m = y >= 0 && y < int(h) ? min(m, src.read(uint2(gid.x, y)).r) : 0;
    }
    dst.write(float4(m), gid);
}

kernel void innerMaskBand(texture2d<float, access::read> mask [[texture(0)]],
                          texture2d<float, access::read> eroded [[texture(1)]],
                          texture2d<float, access::write> dst [[texture(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint w = mask.get_width(), h = mask.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float band = max(0.0, mask.read(gid).r - eroded.read(gid).r);
    dst.write(float4(band), gid);
}

kernel void invertMaskR(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint w = src.get_width(), h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    dst.write(float4(clamp(1.0 - src.read(gid).r, 0.0, 1.0)), gid);
}

// Matte decontamination — the core ghost-edge fix.
//
// A silhouette pixel of the original photo is already a mixture of the subject
// and the background it was shot against: C = a*F + (1-a)*B. Compositing that
// raw pixel over a *shifted* background leaves a copy of the ORIGINAL
// background fused to the subject's rim, which then slides around with the
// subject — the ghost outline. Recovering the pure foreground colour
//
//     F = (C - (1 - a) * B) / a
//
// makes the later composite a*F + (1-a)*B_new algebraically exact, so the rim
// carries no stale background at all. B comes from the inpainted background,
// which may be lower resolution; it is smooth in this band, so sampling it
// bilinearly costs nothing visually.
kernel void decontaminateForeground(texture2d<float, access::read> color [[texture(0)]],
                                    texture2d<float, access::read> matte [[texture(1)]],
                                    texture2d<float, access::sample> background [[texture(2)]],
                                    texture2d<float, access::write> dst [[texture(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    uint w = color.get_width(), h = color.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler smp(filter::linear, address::clamp_to_edge, coord::normalized);

    float3 C = color.read(gid).rgb;
    float a = clamp(matte.read(gid).r, 0.0, 1.0);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float3 B = background.sample(smp, uv).rgb;

    // The division is only conditioned where the subject actually contributes.
    // Below that the pixel is nearly invisible anyway, so fading back to the
    // observed colour is both safer and visually identical.
    float3 F = clamp((C - (1.0 - a) * B) / max(a, 0.2), 0.0, 1.0);
    float trust = smoothstep(0.02, 0.4, a);
    dst.write(float4(mix(C, F, trust), 1.0), gid);
}
