// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// View-dependent spherical-harmonics color: the bands above the DC term (Gaussian3D.sh0), stored in
// a separate features_rest buffer so the default SH0 path never touches this file.

#ifndef TRAINER_GAUSSIAN_SH_SLANG
#define TRAINER_GAUSSIAN_SH_SLANG

#include "../../common/math.slang"      // SH_C0, shDC
#include "../../common/half_pack.slang"  // fp16x2 packing for features_rest
#include "sh_layout.slang"

// Upper bound on packed uints per gaussian (2 coeffs/uint); the runtime halfFeatUints(rest_floats) <= this.
static const int SH_FEAT_UINTS_MAX = (SH_REST_FLOATS + 1) / 2;

// Real spherical-harmonics band constants (Kerbl et al. / INRIA 3DGS).
static const float SH_C1 = 0.4886025119029199;
static const float SH_C2_0 = 1.0925484305920792;
static const float SH_C2_1 = -1.0925484305920792;
static const float SH_C2_2 = 0.31539156525252005;
static const float SH_C2_3 = -1.0925484305920792;
static const float SH_C2_4 = 0.5462742152960396;
static const float SH_C3_0 = -0.5900435899266435;
static const float SH_C3_1 = 2.890611442640554;
static const float SH_C3_2 = -0.4570457994644658;
static const float SH_C3_3 = 0.3731763325901154;
static const float SH_C3_4 = -0.4570457994644658;
static const float SH_C3_5 = 1.445305721320277;
static const float SH_C3_6 = -0.5900435899266435;

// Pre-clamp SH color 0.5 + C0*sh0 + bands up to active_deg; `dir` = normalize(gaussian - camera) and
// rest[k] is coefficient k+1 as RGB. sh0 is no_diff: its gradient comes from the blend-color gradient.
[Differentiable]
float3 evalSHColor(no_diff float3 sh0, float3 rest[SH_REST_COEFFS],
                   float3 dir, no_diff int active_deg)
{
    float3 c = SH_C0 * sh0;
    if (active_deg >= 1)
    {
        float x = dir.x, y = dir.y, z = dir.z;
        c += -SH_C1 * y * rest[0] + SH_C1 * z * rest[1] - SH_C1 * x * rest[2];
        if (active_deg >= 2)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            c += SH_C2_0 * xy * rest[3]
               + SH_C2_1 * yz * rest[4]
               + SH_C2_2 * (2.0 * zz - xx - yy) * rest[5]
               + SH_C2_3 * xz * rest[6]
               + SH_C2_4 * (xx - yy) * rest[7];
            if (active_deg >= 3)
            {
                c += SH_C3_0 * y * (3.0 * xx - yy) * rest[8]
                   + SH_C3_1 * xy * z * rest[9]
                   + SH_C3_2 * y * (4.0 * zz - xx - yy) * rest[10]
                   + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * rest[11]
                   + SH_C3_4 * x * (4.0 * zz - xx - yy) * rest[12]
                   + SH_C3_5 * z * (xx - yy) * rest[13]
                   + SH_C3_6 * x * (xx - 3.0 * yy) * rest[14];
            }
        }
    }
    return 0.5 + c;
}

// World-space camera center -R^T t, for p_view = R*p_world + t (mul(view, [p,1]) as in project.slang).
float3 cameraCenterWorld(float4x4 view_matrix)
{
    float3x3 R = float3x3(view_matrix);
    float3 t = float3(view_matrix[0][3], view_matrix[1][3], view_matrix[2][3]);
    return -mul(transpose(R), t);
}

// Pre-clamp SH color as a function of the mean, so the backward also reaches the mean via dir (as INRIA does).
[Differentiable]
float3 shColorFromMean(no_diff float3 sh0, float3 rest[SH_REST_COEFFS],
                       float3 mean, no_diff float3 cam_center, no_diff int active_deg)
{
    float3 dir = normalize(mean - cam_center);
    return evalSHColor(sh0, rest, dir, active_deg);
}

// Loads RGB-interleaved fp16 rest coefficients from features_rest; `rest_floats` is the configured
// storage width (3 * per-channel rest coeffs) and coefficients beyond it are zero-filled.
float3[SH_REST_COEFFS] loadSHRest(StructuredBuffer<uint> features_rest, uint gid,
                                 uint rest_floats)
{
    return loadSHRestActive(features_rest, gid, rest_floats, SH_REST_COEFFS);
}

// As loadSHRest, but reads only the first `active_coeffs` (clamped to storage) and zero-fills the rest;
// with active_coeffs = (active_deg+1)^2 - 1 it is bit-identical for the bands evalSHColor uses.
float3[SH_REST_COEFFS] loadSHRestActive(StructuredBuffer<uint> features_rest,
                                        uint gid, uint rest_floats,
                                        uint active_coeffs)
{
    float3 rest[SH_REST_COEFFS];
    uint n_coeffs = min(rest_floats / 3u, active_coeffs);
#if defined(SH_REST_INT8)
    uint base = gid * shRestUints(rest_floats);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
            rest[k] = unpackShInt8(features_rest[base + k]);
        else
            rest[k] = float3(0.0);
    }
#else
    uint base = gid * halfFeatUints(rest_floats);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
        {
            uint s = k * 3u;
            rest[k] = float3(readHalfScalar(features_rest, base, s),
                             readHalfScalar(features_rest, base, s + 1u),
                             readHalfScalar(features_rest, base, s + 2u));
        }
        else
        {
            rest[k] = float3(0.0);
        }
    }
#endif
    return rest;
}

#if defined(SH_REST_INT8)
float shBasisAt(uint k, float3 d)
{
    float x = d.x, y = d.y, z = d.z;
    switch (k)
    {
    case 0u: return -SH_C1 * y;
    case 1u: return SH_C1 * z;
    case 2u: return -SH_C1 * x;
    case 3u: return SH_C2_0 * x * y;
    case 4u: return SH_C2_1 * y * z;
    case 5u: return SH_C2_2 * (2.0 * z * z - x * x - y * y);
    case 6u: return SH_C2_3 * x * z;
    case 7u: return SH_C2_4 * (x * x - y * y);
    case 8u: return SH_C3_0 * y * (3.0 * x * x - y * y);
    case 9u: return SH_C3_1 * x * y * z;
    case 10u: return SH_C3_2 * y * (4.0 * z * z - x * x - y * y);
    case 11u: return SH_C3_3 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y);
    case 12u: return SH_C3_4 * x * (4.0 * z * z - x * x - y * y);
    case 13u: return SH_C3_5 * z * (x * x - y * y);
    default: return SH_C3_6 * x * (x * x - 3.0 * y * y);
    }
}

float3 shBasisGradAt(uint k, float3 d)
{
    float x = d.x, y = d.y, z = d.z;
    float xx = x * x, yy = y * y, zz = z * z;
    switch (k)
    {
    case 0u: return float3(0.0, -SH_C1, 0.0);
    case 1u: return float3(0.0, 0.0, SH_C1);
    case 2u: return float3(-SH_C1, 0.0, 0.0);
    case 3u: return SH_C2_0 * float3(y, x, 0.0);
    case 4u: return SH_C2_1 * float3(0.0, z, y);
    case 5u: return SH_C2_2 * float3(-2.0 * x, -2.0 * y, 4.0 * z);
    case 6u: return SH_C2_3 * float3(z, 0.0, x);
    case 7u: return SH_C2_4 * float3(2.0 * x, -2.0 * y, 0.0);
    case 8u: return SH_C3_0 * float3(6.0 * x * y, 3.0 * xx - 3.0 * yy, 0.0);
    case 9u: return SH_C3_1 * float3(y * z, x * z, x * y);
    case 10u: return SH_C3_2 * float3(-2.0 * x * y, 4.0 * zz - xx - 3.0 * yy, 8.0 * y * z);
    case 11u: return SH_C3_3 * float3(-6.0 * x * z, -6.0 * y * z, 6.0 * zz - 3.0 * xx - 3.0 * yy);
    case 12u: return SH_C3_4 * float3(4.0 * zz - 3.0 * xx - yy, -2.0 * x * y, 8.0 * x * z);
    case 13u: return SH_C3_5 * float3(2.0 * x * z, -2.0 * y * z, xx - yy);
    default: return SH_C3_6 * float3(3.0 * xx - 3.0 * yy, -6.0 * x * y, 0.0);
    }
}

void shUnitDir(float3 mean, float3 cam_center, out float3 dir, out float inv_r)
{
    float3 p = mean - cam_center;
    float r2 = dot(p, p);
    inv_r = (r2 > 0.0) ? rsqrt(r2) : 0.0;
    dir = p * inv_r;
}

float3 shEvalRawInt8Stream(
    float3 sh0, float3 dir, uint n_coeffs, uint pbase,
    StructuredBuffer<uint> features_rest)
{
    float3 c = 0.5 + SH_C0 * sh0;
    if (n_coeffs >= 3u)
    {
        float x = dir.x, y = dir.y, z = dir.z;
        c += -SH_C1 * y * unpackShInt8(features_rest[pbase + 0u]);
        c +=  SH_C1 * z * unpackShInt8(features_rest[pbase + 1u]);
        c += -SH_C1 * x * unpackShInt8(features_rest[pbase + 2u]);
        if (n_coeffs >= 8u)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            c += SH_C2_0 * xy * unpackShInt8(features_rest[pbase + 3u]);
            c += SH_C2_1 * yz * unpackShInt8(features_rest[pbase + 4u]);
            c += SH_C2_2 * (2.0 * zz - xx - yy) * unpackShInt8(features_rest[pbase + 5u]);
            c += SH_C2_3 * xz * unpackShInt8(features_rest[pbase + 6u]);
            c += SH_C2_4 * (xx - yy) * unpackShInt8(features_rest[pbase + 7u]);
            if (n_coeffs >= 15u)
            {
                c += SH_C3_0 * y * (3.0 * xx - yy) * unpackShInt8(features_rest[pbase + 8u]);
                c += SH_C3_1 * xy * z * unpackShInt8(features_rest[pbase + 9u]);
                c += SH_C3_2 * y * (4.0 * zz - xx - yy) * unpackShInt8(features_rest[pbase + 10u]);
                c += SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * unpackShInt8(features_rest[pbase + 11u]);
                c += SH_C3_4 * x * (4.0 * zz - xx - yy) * unpackShInt8(features_rest[pbase + 12u]);
                c += SH_C3_5 * z * (xx - yy) * unpackShInt8(features_rest[pbase + 13u]);
                c += SH_C3_6 * x * (xx - 3.0 * yy) * unpackShInt8(features_rest[pbase + 14u]);
                return c;
            }
            for (uint k = 8u; k < n_coeffs; ++k)
                c += shBasisAt(k, dir) * unpackShInt8(features_rest[pbase + k]);
            return c;
        }
        for (uint k = 3u; k < n_coeffs; ++k)
            c += shBasisAt(k, dir) * unpackShInt8(features_rest[pbase + k]);
        return c;
    }
    for (uint k = 0u; k < n_coeffs; ++k)
        c += shBasisAt(k, dir) * unpackShInt8(features_rest[pbase + k]);
    return c;
}
#endif

#endif // TRAINER_GAUSSIAN_SH_SLANG
