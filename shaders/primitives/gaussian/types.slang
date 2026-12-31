// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Gaussian storage and optimizer-state structs. Python reads their layout by reflection.

#ifndef TRAINER_GAUSSIAN_TYPES
#define TRAINER_GAUSSIAN_TYPES

struct Gaussian3D
{
    float3 mean;
    float3 log_scale;
    float4 rot_quat;   // (w, x, y, z)
    float opacity;     // pre-sigmoid logit
    float3 sh0;        // linear RGB = 0.5 + C0 * sh0
};

// Offsets of each field in the flat gradient/optimizer channel order.
namespace GaussianChannel
{
    static const uint Mean = 0u;
    static const uint LogScale = 3u;
    static const uint Rotation = 6u;
    static const uint Opacity = 10u;
    static const uint Color = 11u;
    static const int Count = 14;
}

void normalizeGaussian3D(inout Gaussian3D primitive)
{
    primitive.rot_quat = normalize(primitive.rot_quat);
}

// Adam (m, v) per optimized field, in Gaussian3D field order.
struct AdamMoments
{
    float3 mean_m;
    float3 mean_v;
    float3 log_scale_m;
    float3 log_scale_v;
    float4 rot_m;
    float4 rot_v;
    float opacity_m;
    float opacity_v;
    float3 color_m;
    float3 color_v;
};

#include "../../common/adam_precision.slang"

#if defined(MAIN_ADAM_FP8)
struct AdamState
{
    uint2 mean_op_mv;    // 3x (m, root_v) for mean + 1x (m, root_v) for opacity
    uint3 scale_col_mv;  // 3x (m, root_v) for log_scale + 3x (m, root_v) for sh0
    uint2 rot_mv;        // 4x (m, root_v) for rot_quat
    uint2 exps;          // x=(mean_m, mean_rv, scale_m, scale_rv), y=(rot_m, rot_rv, op, col)
#ifdef TRACK_OPACITY_MOMENT_AGE
    uint opacity_age;
#endif
};

float2 _unpackFp8Pair(uint half_word, float m_scale, float rv_scale)
{
    uint b0 = half_word & 0xFFu;
    uint b1 = (half_word >> 8u) & 0xFFu;
    float m = float(bit_cast<FloatE4M3>(uint8_t(b0))) * m_scale;
    float rv = float(bit_cast<FloatE4M3>(uint8_t(b1))) * rv_scale;
    return float2(m, rv * rv);
}

uint _packFp8Pair(float m, float v, float m_inv, float rv_inv, inout uint rng)
{
    float ms = clamp(m * m_inv, -FP8_E4M3_MAX, FP8_E4M3_MAX);
    float rs = fp8StochRoundNonNeg(sqrt(max(v, 0.0)) * rv_inv, rng);
    uint b0 = uint(bit_cast<uint8_t>(FloatE4M3(ms)));
    uint b1 = uint(bit_cast<uint8_t>(FloatE4M3(rs)));
    return b0 | (b1 << 8u);
}

int _fp8ExpFor(float amax)
{
    if (amax == 0.0) return 0;
    return clamp(int(asuint(amax) >> 23u) - 127 - 7, -126, 120);
}

AdamMoments loadAdamMoments(AdamState s)
{
    AdamMoments m;
    float me = fp8Pow2(fp8UnpackExp(s.exps.x, 0u));
    float mrv = fp8Pow2(fp8UnpackExp(s.exps.x, 1u));
    float se = fp8Pow2(fp8UnpackExp(s.exps.x, 2u));
    float srv = fp8Pow2(fp8UnpackExp(s.exps.x, 3u));
    float re = fp8Pow2(fp8UnpackExp(s.exps.y, 0u));
    float rrv = fp8Pow2(fp8UnpackExp(s.exps.y, 1u));
    float oe = fp8Pow2(fp8UnpackExp(s.exps.y, 2u));
    float ce = fp8Pow2(fp8UnpackExp(s.exps.y, 3u));

    float2 mx = _unpackFp8Pair(s.mean_op_mv.x & 0xFFFFu, me, mrv);
    float2 my = _unpackFp8Pair(s.mean_op_mv.x >> 16u, me, mrv);
    float2 mz = _unpackFp8Pair(s.mean_op_mv.y & 0xFFFFu, me, mrv);
    float2 op = _unpackFp8Pair(s.mean_op_mv.y >> 16u, oe, oe);
    m.mean_m = float3(mx.x, my.x, mz.x);
    m.mean_v = float3(mx.y, my.y, mz.y);
    m.opacity_m = op.x;
    m.opacity_v = op.y;

    float2 sx = _unpackFp8Pair(s.scale_col_mv.x & 0xFFFFu, se, srv);
    float2 sy = _unpackFp8Pair(s.scale_col_mv.x >> 16u, se, srv);
    float2 sz = _unpackFp8Pair(s.scale_col_mv.y & 0xFFFFu, se, srv);
    float2 cx = _unpackFp8Pair(s.scale_col_mv.y >> 16u, ce, ce);
    float2 cy = _unpackFp8Pair(s.scale_col_mv.z & 0xFFFFu, ce, ce);
    float2 cz = _unpackFp8Pair(s.scale_col_mv.z >> 16u, ce, ce);
    m.log_scale_m = float3(sx.x, sy.x, sz.x);
    m.log_scale_v = float3(sx.y, sy.y, sz.y);
    m.color_m = float3(cx.x, cy.x, cz.x);
    m.color_v = float3(cx.y, cy.y, cz.y);

    float2 r0 = _unpackFp8Pair(s.rot_mv.x & 0xFFFFu, re, rrv);
    float2 r1 = _unpackFp8Pair(s.rot_mv.x >> 16u, re, rrv);
    float2 r2 = _unpackFp8Pair(s.rot_mv.y & 0xFFFFu, re, rrv);
    float2 r3 = _unpackFp8Pair(s.rot_mv.y >> 16u, re, rrv);
    m.rot_m = float4(r0.x, r1.x, r2.x, r3.x);
    m.rot_v = float4(r0.y, r1.y, r2.y, r3.y);
    return m;
}

AdamState storeAdamMoments(AdamMoments m, uint seed)
{
    AdamState s;
    uint rng = seed;
    int e_mm = _fp8ExpFor(max(abs(m.mean_m.x), max(abs(m.mean_m.y), abs(m.mean_m.z))));
    int e_mr = _fp8ExpFor(sqrt(max(m.mean_v.x, max(m.mean_v.y, m.mean_v.z))));
    int e_sm = _fp8ExpFor(max(abs(m.log_scale_m.x), max(abs(m.log_scale_m.y), abs(m.log_scale_m.z))));
    int e_sr = _fp8ExpFor(sqrt(max(m.log_scale_v.x, max(m.log_scale_v.y, m.log_scale_v.z))));
    int e_rm = _fp8ExpFor(max(max(abs(m.rot_m.x), abs(m.rot_m.y)), max(abs(m.rot_m.z), abs(m.rot_m.w))));
    int e_rr = _fp8ExpFor(sqrt(max(max(m.rot_v.x, m.rot_v.y), max(m.rot_v.z, m.rot_v.w))));
    int e_op = _fp8ExpFor(max(abs(m.opacity_m), sqrt(max(m.opacity_v, 0.0))));
    int e_co = _fp8ExpFor(max(max(abs(m.color_m.x), abs(m.color_m.y)),
                              max(abs(m.color_m.z), sqrt(max(m.color_v.x, max(m.color_v.y, m.color_v.z))))));

    float im = fp8Pow2(-e_mm), imr = fp8Pow2(-e_mr);
    float is_ = fp8Pow2(-e_sm), isr = fp8Pow2(-e_sr);
    float ir = fp8Pow2(-e_rm), irr = fp8Pow2(-e_rr);
    float io = fp8Pow2(-e_op), ic = fp8Pow2(-e_co);

    s.mean_op_mv.x = _packFp8Pair(m.mean_m.x, m.mean_v.x, im, imr, rng)
                   | (_packFp8Pair(m.mean_m.y, m.mean_v.y, im, imr, rng) << 16u);
    s.mean_op_mv.y = _packFp8Pair(m.mean_m.z, m.mean_v.z, im, imr, rng)
                   | (_packFp8Pair(m.opacity_m, m.opacity_v, io, io, rng) << 16u);
    s.scale_col_mv.x = _packFp8Pair(m.log_scale_m.x, m.log_scale_v.x, is_, isr, rng)
                     | (_packFp8Pair(m.log_scale_m.y, m.log_scale_v.y, is_, isr, rng) << 16u);
    s.scale_col_mv.y = _packFp8Pair(m.log_scale_m.z, m.log_scale_v.z, is_, isr, rng)
                     | (_packFp8Pair(m.color_m.x, m.color_v.x, ic, ic, rng) << 16u);
    s.scale_col_mv.z = _packFp8Pair(m.color_m.y, m.color_v.y, ic, ic, rng)
                     | (_packFp8Pair(m.color_m.z, m.color_v.z, ic, ic, rng) << 16u);
    s.rot_mv.x = _packFp8Pair(m.rot_m.x, m.rot_v.x, ir, irr, rng)
               | (_packFp8Pair(m.rot_m.y, m.rot_v.y, ir, irr, rng) << 16u);
    s.rot_mv.y = _packFp8Pair(m.rot_m.z, m.rot_v.z, ir, irr, rng)
               | (_packFp8Pair(m.rot_m.w, m.rot_v.w, ir, irr, rng) << 16u);
    s.exps.x = uint(e_mm & 0xFF) | (uint(e_mr & 0xFF) << 8u)
             | (uint(e_sm & 0xFF) << 16u) | (uint(e_sr & 0xFF) << 24u);
    s.exps.y = uint(e_rm & 0xFF) | (uint(e_rr & 0xFF) << 8u)
             | (uint(e_op & 0xFF) << 16u) | (uint(e_co & 0xFF) << 24u);
#ifdef TRACK_OPACITY_MOMENT_AGE
    s.opacity_age = 0u;
#endif
    return s;
}
#elif defined(ADAM_MOMENTS_BF16)
struct AdamState
{
    uint3 mean_mv;       // bf16 (m, v)
    uint3 log_scale_mv;
    uint4 rot_mv;
    uint opacity_mv;
    uint3 color_mv;
#ifdef TRACK_OPACITY_MOMENT_AGE
    uint opacity_age;
#endif
};

AdamMoments loadAdamMoments(AdamState s)
{
    AdamMoments m;
    m.mean_m = bf16Lo(s.mean_mv);
    m.mean_v = bf16Hi(s.mean_mv);
    m.log_scale_m = bf16Lo(s.log_scale_mv);
    m.log_scale_v = bf16Hi(s.log_scale_mv);
    m.rot_m = bf16Lo(s.rot_mv);
    m.rot_v = bf16Hi(s.rot_mv);
    m.opacity_m = bf16Lo(s.opacity_mv);
    m.opacity_v = bf16Hi(s.opacity_mv);
    m.color_m = bf16Lo(s.color_mv);
    m.color_v = bf16Hi(s.color_mv);
    return m;
}

AdamState storeAdamMoments(AdamMoments m, uint seed)
{
    AdamState s;
    uint rng = seed;
    s.mean_mv = packBf16(m.mean_m, m.mean_v, rng);
    s.log_scale_mv = packBf16(m.log_scale_m, m.log_scale_v, rng);
    s.rot_mv = packBf16(m.rot_m, m.rot_v, rng);
    s.opacity_mv = packBf16(m.opacity_m, m.opacity_v, rng);
    s.color_mv = packBf16(m.color_m, m.color_v, rng);
#ifdef TRACK_OPACITY_MOMENT_AGE
    s.opacity_age = 0u;
#endif
    return s;
}
#else
struct AdamState
{
    AdamMoments moments;
#ifdef TRACK_OPACITY_MOMENT_AGE
    uint opacity_age;
#endif
};

AdamMoments loadAdamMoments(AdamState s)
{
    return s.moments;
}

AdamState storeAdamMoments(AdamMoments m, uint seed)
{
    AdamState s;
    s.moments = m;
#ifdef TRACK_OPACITY_MOMENT_AGE
    s.opacity_age = 0u;
#endif
    return s;
}
#endif

#endif // TRAINER_GAUSSIAN_TYPES
