// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Each 32x8 group computes 32x16 pixels. Two vertically adjacent pixels
// share each stencil tap. The moment subtraction remains FP32.
#include "../rasterize/tile_binned/fast_common.slang"

static const uint WIDTH = 32u;
static const uint HEIGHT = 16u;
static const uint LANES = WIDTH * HEIGHT / 2u;
static const uint IW = WIDTH + 4u;
static const uint MW = WIDTH + 2u;
static const float W[3] = {0.307801329123, 0.384397341753, 0.307801329123};
static const float C1 = 0.0001;
static const float C2 = 0.0009;

groupshared float3 image_x[IW * (HEIGHT + 4u)];
groupshared float3 image_y[IW * (HEIGHT + 4u)];
groupshared half3 map1[MW * (HEIGHT + 2u)];
groupshared half3 map2[MW * (HEIGHT + 2u)];
groupshared half3 map3[MW * (HEIGHT + 2u)];

bool insideFrame(int2 p, uint2 dims)
{
    return all(p >= int2(0)) && all(p < int2(dims));
}

[shader("compute")]
[numthreads(32, 8, 1)]
void ssimGradient3Pairs(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    RWTexture2D<float4> output_image,
    RWTexture2D<float4> target_image,
    RWTexture2D<float4> dL_dC,
    uniform uint2 frame_dim,
    uniform uint views,
    uniform float lambda_ssim,
    uniform float w_alpha,
    uniform float lambda_l2)
{
    uint lane = gtid.y * WIDTH + gtid.x;
    int2 origin = int2(gid.xy * uint2(WIDTH, HEIGHT));
    uint2 offset = atlasPixel(uint2(0), gid.z, views, frame_dim.y);
    [ForceUnroll]
    for (uint iter = 0u; iter < (IW * (HEIGHT + 4u) + LANES - 1u) / LANES; ++iter)
    {
        uint i = lane + iter * LANES;
        if (i >= IW * (HEIGHT + 4u)) continue;
        int2 p = origin + int2(i % IW, i / IW) - 2;
        float3 x = 0.0, y = 0.0;
        if (insideFrame(p, frame_dim))
        {
            x = output_image[uint2(p) + offset].rgb;
            y = target_image[uint2(p) + offset].rgb;
        }
        image_x[i] = x;
        image_y[i] = y;
    }
    GroupMemoryBarrierWithGroupSync();

    [ForceUnroll]
    for (uint iter = 0u; iter < (MW * (HEIGHT + 2u) + LANES - 1u) / LANES; ++iter)
    {
        uint i = lane + iter * LANES;
        if (i >= MW * (HEIGHT + 2u)) continue;
        uint2 q = uint2(i % MW, i / MW);
        float3 m1 = 0.0, m2 = 0.0, m3 = 0.0;
        if (insideFrame(origin + int2(q) - 1, frame_dim))
        {
            float3 mx = 0.0, my = 0.0, xx = 0.0, yy = 0.0, xy = 0.0;
            [ForceUnroll]
            for (uint dy = 0; dy < 3; ++dy)
            {
                [ForceUnroll]
                for (uint dx = 0; dx < 3; ++dx)
                {
                    uint j = (q.y + dy) * IW + q.x + dx;
                    float3 x = image_x[j], y = image_y[j];
                    float w = W[dx] * W[dy];
                    mx += w * x;
                    my += w * y;
                    xx += w * x * x;
                    yy += w * y * y;
                    xy += w * x * y;
                }
            }
            float3 a = 2.0 * mx * my + C1;
            float3 b = 2.0 * (xy - mx * my) + C2;
            float3 c = mx * mx + my * my + C1;
            float3 d = (xx - mx * mx) + (yy - my * my) + C2;
            float3 inv_c = 1.0 / c;
            float3 inv_d = 1.0 / d;
            float3 inv_cd = inv_c * inv_d;
            float3 ds_dmx = (2.0 * b * inv_cd) * (my - mx * a * inv_c);
            float3 ds_dvar = -(a * b * inv_cd) * inv_d;
            float3 ds_dcov = 2.0 * a * inv_cd;
            uint center = (q.y + 1u) * IW + q.x + 1u;
            // Shift the derivative intercept to the window center before packing.
            m1 = ds_dmx + 2.0 * (image_x[center] - mx) * ds_dvar
               + (image_y[center] - my) * ds_dcov;
            m2 = 2.0 * ds_dvar;
            m3 = ds_dcov;
        }
        map1[i] = half3(m1);
        map2[i] = half3(m2);
        map3[i] = half3(m3);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 p = uint2(origin) + uint2(gtid.x, gtid.y * 2u);
    if (any(p >= frame_dim)) return;
    uint center = (gtid.y * 2u + 2u) * IW + gtid.x + 2u;
    float3 x0 = image_x[center], x1 = image_x[center + IW];
    float3 y0 = image_y[center], y1 = image_y[center + IW];
    float4 first = 0.0, second = 0.0;
    [ForceUnroll]
    for (uint channel = 0; channel < 3; ++channel)
    {
        half2 cm = half2(0.0);
        float2 x = float2(x0[channel], x1[channel]);
        float2 y = float2(y0[channel], y1[channel]);
        [ForceUnroll]
        for (uint dy = 0; dy < 3; ++dy)
        {
            [ForceUnroll]
            for (uint dx = 0; dx < 3; ++dx)
            {
                uint j = (gtid.y * 2u + dy) * MW + gtid.x + dx;
                half w = half(W[dx] * W[dy]);
                uint k = (gtid.y * 2u + dy + 1u) * IW + gtid.x + dx + 1u;
                half2 dx_pair = half2(x - float2(image_x[k][channel], image_x[k + IW][channel]));
                half2 dy_pair = half2(y - float2(image_y[k][channel], image_y[k + IW][channel]));
                half2 grad = half2(map1[j][channel], map1[j + MW][channel]);
                grad += dx_pair * half2(map2[j][channel], map2[j + MW][channel]);
                grad += dy_pair * half2(map3[j][channel], map3[j + MW][channel]);
                cm += w * grad;
            }
        }
        float2 diff = x - y;
        float2 grad = -lambda_ssim * float2(cm)
                    + (1.0 - lambda_ssim) * sign(diff) + 2.0 * lambda_l2 * diff;
        first[channel] = grad.x;
        second[channel] = grad.y;
    }
    uint2 dst = p + offset;
    if (w_alpha > 0.0) first.a = w_alpha * sign(output_image[dst].a - target_image[dst].a);
    dL_dC[dst] = first;
    if (p.y + 1u < frame_dim.y)
    {
        dst.y += 1u;
        if (w_alpha > 0.0) second.a = w_alpha * sign(output_image[dst].a - target_image[dst].a);
        dL_dC[dst] = second;
    }
}
