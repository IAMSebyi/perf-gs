// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Fused per-gaussian backward + densify-stat fold + Adam step.
// Runs in place of:
//   projectionBackwardAoS -> shBackward -> accumulateIter -> adamStep -> adamStepRest
// eliminating all intermediate grad_params (291 MB), features_rest_grad (125-239 MB), and
// screen_x/y (42 MB) DRAM round-trips (~1.8 GB/step saved at 2.5M splats).

#include "../common/types.slang"
#include "../common/math.slang"
#include "../common/half_pack.slang"
#include "../primitives/gaussian/project.slang"
#include "../primitives/gaussian/eval.slang"
#include "../primitives/gaussian/sh.slang"
#include "common/execution.slang"
#include "adam_common.slang"
#include "../rasterize/tile_binned/fast_common.slang"

struct MainGrads
{
    float3 mean;
    float3 log_scale;
    float4 rot;
    float  opacity;
};

struct FusedAdamConfig
{
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_opacity;
    float lr_color;
    float lr_rest;
    float bias_correction1;
    float bias_correction2;
    float beta1;
    float beta2;
    float eps;
    float w_opacity_entropy;
    float w_scale_decoupled;
    float pixels_per_step;
    float2 frame_dim;
    float pixel_scale;
    uint  mip_enabled;
    float kernel_size;
    uint  track_screen_grad;
    uint  track_blend_weight;
    uint  active_sh_degree;
    uint  rest_floats;
    uint  active_rest_floats;
    uint  max_splats;
    uint  step;
    uint  sparse_adam;
    uint  use_active_bits;
};

float3[SH_REST_COEFFS] loadSHRestActiveRW(
    RWStructuredBuffer<uint> features_rest, uint gid, uint rest_floats, uint active_coeffs,
    out uint packed_raw[SH_FEAT_UINTS_MAX])
{
    float3 rest[SH_REST_COEFFS];
#if defined(SH_REST_INT8)
    uint base = gid * shRestUints(rest_floats);
    uint n_coeffs = min(rest_floats / 3u, active_coeffs);
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
        packed_raw[u] = 0u;
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < n_coeffs)
        {
            uint raw = features_rest[base + k];
            packed_raw[k] = raw;
            rest[k] = unpackShInt8(raw);
        }
        else
        {
            rest[k] = float3(0.0);
        }
    }
#else
    float scalars[SH_REST_FLOATS];
    uint base = gid * halfFeatUints(rest_floats);
    uint active_scalars = min(active_coeffs * 3u, rest_floats);
    uint fu_act = halfFeatUints(active_scalars);
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        uint raw = (u < fu_act) ? features_rest[base + u] : 0u;
        packed_raw[u] = raw;
        float2 p = unpackHalf2x(raw);
        uint s0 = u * 2u;
        if (s0 < uint(SH_REST_FLOATS)) scalars[s0] = p.x;
        if (s0 + 1u < uint(SH_REST_FLOATS)) scalars[s0 + 1u] = p.y;
    }
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k < active_coeffs && (k * 3u + 2u) < rest_floats)
            rest[k] = float3(scalars[k * 3u], scalars[k * 3u + 1u], scalars[k * 3u + 2u]);
        else
            rest[k] = float3(0.0);
    }
#endif
    return rest;
}

void writeSHRestActive(
    RWStructuredBuffer<uint> features_rest, uint pbase, uint active, uint fu,
    float3 rest[SH_REST_COEFFS], uint packed_raw[SH_FEAT_UINTS_MAX], inout uint rng)
{
#if defined(SH_REST_INT8)
    uint active_coeffs = active / 3u;
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k >= active_coeffs) break;
        uint packed_out = packShInt8(rest[k], nextRoundingNoise(rng));
        if (packed_out != packed_raw[k])
            features_rest[pbase + k] = packed_out;
    }
#else
    [ForceUnroll]
    for (uint u = 0u; u < uint(SH_FEAT_UINTS_MAX); ++u)
    {
        if (u >= fu) break;
        uint s0 = u * 2u, s1 = s0 + 1u;
        uint k0 = min(s0 / 3u, uint(SH_REST_COEFFS) - 1u), c0 = s0 % 3u;
        float3 v0 = rest[k0];
        float p0 = (c0 == 0u) ? v0.x : (c0 == 1u ? v0.y : v0.z);
        float p1 = 0.0;
        if (s1 < active)
        {
            uint k1 = min(s1 / 3u, uint(SH_REST_COEFFS) - 1u), c1 = s1 % 3u;
            float3 v1 = rest[k1];
            p1 = (c1 == 0u) ? v1.x : (c1 == 1u ? v1.y : v1.z);
        }
        uint packed_out = packHalf2x(p0, p1);
        if (packed_out != packed_raw[u])
            features_rest[pbase + u] = packed_out;
    }
#endif
}

bool runFusedCoreAccum(
    uint gid,
    uint view,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    FusedAdamConfig cfg,
    inout MainGrads grads_acc,
    out float3 g_color_out,
    out bool any_color)
{
    uint base = (view * cfg.max_splats + gid) * SEED_AOS_STRIDE;
    float s0 = seed_aos[base + 0u], s1 = seed_aos[base + 1u];
    float s2 = seed_aos[base + 2u], s3 = seed_aos[base + 3u];
    float s4 = seed_aos[base + 4u], s5 = seed_aos[base + 5u];
    float s6 = seed_aos[base + 6u], s7 = seed_aos[base + 7u];
    float s8 = seed_aos[base + 8u], s9 = seed_aos[base + 9u];
    float s10 = seed_aos[base + 10u], s11 = seed_aos[base + 11u];
    float4 sA = float4(s0, s1, s2, s3);
    float4 sB = float4(s4, s5, s6, s7);
    float4 sC = float4(s8, s9, s10, s11);

    bool any_geom = (s0 != 0.0 || s1 != 0.0 || s2 != 0.0 || s3 != 0.0 || s4 != 0.0 || s5 != 0.0);
    any_color = (s6 != 0.0 || s7 != 0.0 || s8 != 0.0);
    bool any_aux = any_color || (s9 != 0.0 || s10 != 0.0 || s11 != 0.0);

    if (any_geom || any_aux)
    {
        [unroll]
        for (uint k = 0u; k < SEED_AOS_STRIDE; ++k)
            seed_aos[base + k] = 0.0;
    }

    if (cfg.track_screen_grad != 0u && (sC.y != 0.0 || sC.z != 0.0))
    {
        float fx = sC.y * (cfg.frame_dim.x * 0.5);
        float fy = sC.z * (cfg.frame_dim.y * 0.5);
        float m = sqrt(fx * fx + fy * fy);
        grad_mean_2d_mag_accum[gid] = grad_mean_2d_mag_accum[gid] + toFixed(m * cfg.pixel_scale);
        visibility_count_accum[gid] = visibility_count_accum[gid] + 1u;
    }
    if (cfg.track_blend_weight != 0u && sC.w != 0.0)
        blend_weight_accum[gid] = blend_weight_accum[gid] + toFixed(sC.w);

    if (cfg.sparse_adam != 0u && !any_geom && !any_color)
    {
        g_color_out = float3(0.0);
        return false;
    }

    Gaussian3D g_in = gaussians[gid];
    g_color_out = float3(sB.z, sB.w, sC.x);

    if (any_geom)
    {
        GaussianModel model;
        model.mean = g_in.mean;
        model.log_scale = g_in.log_scale;
        model.rot_quat = g_in.rot_quat;
        var dp_model = diffPair(model);

        float f3d = (cfg.mip_enabled != 0u) ? filter_3D[gid] : 0.0;
        float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
        model.projectInto(camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);
        var dp_cov2d = diffPair(cov2d);
        bwd_diff(conicFromCov)(dp_cov2d, float3(sA.z, sA.w, sB.x));
        if (sB.y != 0.0)
        {
            var dp_logit = diffPair(g_in.opacity);
            var dp_comp = diffPair(comp);
            bwd_diff(splatAmplitude)(dp_logit, dp_comp, sB.y);
            grads_acc.opacity += dp_logit.d;
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, dp_comp.d);
        }
        else
        {
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, 0.0);
        }
        grads_acc.mean += dp_model.d.mean;
        grads_acc.log_scale += dp_model.d.log_scale;
        grads_acc.rot += dp_model.d.rot_quat;
    }

    return true;
}

bool runFusedCore(
    uint gid,
    uint view,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    FusedAdamConfig cfg,
    out Gaussian3D g_loaded,
    out MainGrads grads,
    out float3 g_color_out,
    out bool any_color)
{
    uint base = (view * cfg.max_splats + gid) * SEED_AOS_STRIDE;
    float s0 = seed_aos[base + 0u], s1 = seed_aos[base + 1u];
    float s2 = seed_aos[base + 2u], s3 = seed_aos[base + 3u];
    float s4 = seed_aos[base + 4u], s5 = seed_aos[base + 5u];
    float s6 = seed_aos[base + 6u], s7 = seed_aos[base + 7u];
    float s8 = seed_aos[base + 8u], s9 = seed_aos[base + 9u];
    float s10 = seed_aos[base + 10u], s11 = seed_aos[base + 11u];
    float4 sA = float4(s0, s1, s2, s3);
    float4 sB = float4(s4, s5, s6, s7);
    float4 sC = float4(s8, s9, s10, s11);

    bool any_geom = (s0 != 0.0 || s1 != 0.0 || s2 != 0.0 || s3 != 0.0 || s4 != 0.0 || s5 != 0.0);
    any_color = (s6 != 0.0 || s7 != 0.0 || s8 != 0.0);
    bool any_aux = any_color || (s9 != 0.0 || s10 != 0.0 || s11 != 0.0);

    if (any_geom || any_aux)
    {
        [unroll]
        for (uint k = 0u; k < SEED_AOS_STRIDE; ++k)
            seed_aos[base + k] = 0.0;
    }

    if (cfg.track_screen_grad != 0u && (sC.y != 0.0 || sC.z != 0.0))
    {
        float fx = sC.y * (cfg.frame_dim.x * 0.5);
        float fy = sC.z * (cfg.frame_dim.y * 0.5);
        float m = sqrt(fx * fx + fy * fy);
        grad_mean_2d_mag_accum[gid] = grad_mean_2d_mag_accum[gid] + toFixed(m * cfg.pixel_scale);
        visibility_count_accum[gid] = visibility_count_accum[gid] + 1u;
    }
    if (cfg.track_blend_weight != 0u && sC.w != 0.0)
        blend_weight_accum[gid] = blend_weight_accum[gid] + toFixed(sC.w);

    grads = (MainGrads)0;
    if (cfg.sparse_adam != 0u && !any_geom && !any_color)
    {
        g_loaded = (Gaussian3D)0;
        g_color_out = float3(0.0);
        return false;
    }

    g_loaded = gaussians[gid];
    g_color_out = float3(sB.z, sB.w, sC.x);

    if (any_geom)
    {
        GaussianModel model;
        model.mean = g_loaded.mean;
        model.log_scale = g_loaded.log_scale;
        model.rot_quat = g_loaded.rot_quat;
        var dp_model = diffPair(model);

        float f3d = (cfg.mip_enabled != 0u) ? filter_3D[gid] : 0.0;
        float2 mean_2d; float3 cov2d; float depth_vs, cov2d_det, comp;
        model.projectInto(camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                          mean_2d, cov2d, depth_vs, cov2d_det, comp);
        var dp_cov2d = diffPair(cov2d);
        bwd_diff(conicFromCov)(dp_cov2d, float3(sA.z, sA.w, sB.x));
        if (sB.y != 0.0)
        {
            var dp_logit = diffPair(g_loaded.opacity);
            var dp_comp = diffPair(comp);
            bwd_diff(splatAmplitude)(dp_logit, dp_comp, sB.y);
            grads.opacity = dp_logit.d;
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, dp_comp.d);
        }
        else
        {
            bwd_diff(projectModel<GaussianModel>)(
                dp_model, camera[view], f3d, cfg.kernel_size, cfg.mip_enabled,
                sA.xy, dp_cov2d.d, 0.0, 0.0, 0.0);
        }
        grads.mean = dp_model.d.mean;
        grads.log_scale = dp_model.d.log_scale;
        grads.rot = dp_model.d.rot_quat;
    }

    return true;
}

#if defined(SH_REST_INT8) && defined(SH_ADAM_FP8)
float3 shEvalRawStream(
    float3 sh0, float3 dir, uint n_coeffs, uint pbase,
    RWStructuredBuffer<uint> features_rest)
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

float3 shMeanGradStream(
    float3 seed, float3 dir, float inv_r, uint n_coeffs, uint pbase,
    RWStructuredBuffer<uint> features_rest)
{
    float3 dL_ddir = float3(0.0);
    if (n_coeffs >= 3u)
    {
        float x = dir.x, y = dir.y, z = dir.z;
        dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 0u])) * float3(0.0, -SH_C1, 0.0);
        dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 1u])) * float3(0.0, 0.0, SH_C1);
        dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 2u])) * float3(-SH_C1, 0.0, 0.0);
        if (n_coeffs >= 8u)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 3u])) * (SH_C2_0 * float3(y, x, 0.0));
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 4u])) * (SH_C2_1 * float3(0.0, z, y));
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 5u])) * (SH_C2_2 * float3(-2.0 * x, -2.0 * y, 4.0 * z));
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 6u])) * (SH_C2_3 * float3(z, 0.0, x));
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 7u])) * (SH_C2_4 * float3(2.0 * x, -2.0 * y, 0.0));
            if (n_coeffs >= 15u)
            {
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 8u]))  * (SH_C3_0 * float3(6.0 * x * y, 3.0 * xx - 3.0 * yy, 0.0));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 9u]))  * (SH_C3_1 * float3(y * z, x * z, x * y));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 10u])) * (SH_C3_2 * float3(-2.0 * x * y, 4.0 * zz - xx - 3.0 * yy, 8.0 * y * z));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 11u])) * (SH_C3_3 * float3(-6.0 * x * z, -6.0 * y * z, 6.0 * zz - 3.0 * xx - 3.0 * yy));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 12u])) * (SH_C3_4 * float3(4.0 * zz - 3.0 * xx - yy, -2.0 * x * y, 8.0 * x * z));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 13u])) * (SH_C3_5 * float3(2.0 * x * z, -2.0 * y * z, xx - yy));
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + 14u])) * (SH_C3_6 * float3(3.0 * xx - 3.0 * yy, -6.0 * x * y, 0.0));
                return (dL_ddir - dot(dL_ddir, dir) * dir) * inv_r;
            }
            for (uint k = 8u; k < n_coeffs; ++k)
                dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + k])) * shBasisGradAt(k, dir);
            return (dL_ddir - dot(dL_ddir, dir) * dir) * inv_r;
        }
        for (uint k = 3u; k < n_coeffs; ++k)
            dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + k])) * shBasisGradAt(k, dir);
        return (dL_ddir - dot(dL_ddir, dir) * dir) * inv_r;
    }
    for (uint k = 0u; k < n_coeffs; ++k)
        dL_ddir += dot(seed, unpackShInt8(features_rest[pbase + k])) * shBasisGradAt(k, dir);
    return (dL_ddir - dot(dL_ddir, dir) * dir) * inv_r;
}

void updateShCoeffFp8Int8(
    uint gid, uint k, uint el, uint prev_e, inout uint next_e, uint pbase, float3 g3,
    float om_b1, float v_weight, float inv_bc2_sqrt, float step_scale, float root_floor,
    inout uint rng, RWStructuredBuffer<uint> features_rest, RWStructuredBuffer<uint> adam_rest,
    FusedAdamConfig cfg)
{
    if (any(isnan(g3)) || any(isinf(g3))) return;
    uint prev_raw = features_rest[pbase + k];
    float3 rk = unpackShInt8(prev_raw);
    float3 m;
    float root_v;
    uint prev_w;
    loadRestFp8Moments(adam_rest, k, gid, cfg.max_splats, fp8UnpackExp(prev_e, el), m, root_v, prev_w);
    m = cfg.beta1 * m + om_b1 * g3;
    root_v = sqrt(cfg.beta2 * root_v * root_v + v_weight * dot(g3, g3));
    float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
    rk -= (step_scale * inv_den) * m;
    int ne = storeRestFp8Moments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev_w);
    next_e = fp8PackExp(next_e, el, ne);
    uint packed_out = packShInt8(rk, nextRoundingNoise(rng));
    if (packed_out != prev_raw)
        features_rest[pbase + k] = packed_out;
}
#endif

bool hasBadMainGrad(MainGrads g, float3 g_color)
{
    return any(isnan(g.mean)) || any(isinf(g.mean))
        || any(isnan(g.log_scale)) || any(isinf(g.log_scale))
        || any(isnan(g.rot)) || any(isinf(g.rot))
        || isnan(g.opacity) || isinf(g.opacity)
        || any(isnan(g_color)) || any(isinf(g_color));
}

void finishAdamMain(
    uint gid,
    Gaussian3D g,
    MainGrads grads,
    float3 g_color,
    uint live_count,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    FusedAdamConfig cfg)
{
    AdamState old_state = adam_state[gid];
    AdamMoments s = loadAdamMoments(old_state);

    g.mean = adam_vec3(g.mean, grads.mean, s.mean_m, s.mean_v,
                       cfg.lr_mean, cfg.bias_correction1, cfg.bias_correction2,
                       cfg.beta1, cfg.beta2, cfg.eps);

    float3 old_scale = g.log_scale;
    g.log_scale = adam_vec3(g.log_scale, grads.log_scale, s.log_scale_m, s.log_scale_v,
                            cfg.lr_scale, cfg.bias_correction1, cfg.bias_correction2,
                            cfg.beta1, cfg.beta2, cfg.eps);
    if (cfg.w_scale_decoupled > 0.0)
    {
        g.log_scale.x = decoupled_penalty(g.log_scale.x, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.x), s.log_scale_v.x, cfg.bias_correction2, cfg.eps);
        g.log_scale.y = decoupled_penalty(g.log_scale.y, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.y), s.log_scale_v.y, cfg.bias_correction2, cfg.eps);
        g.log_scale.z = decoupled_penalty(g.log_scale.z, cfg.lr_scale,
            cfg.w_scale_decoupled * exp(old_scale.z), s.log_scale_v.z, cfg.bias_correction2, cfg.eps);
    }

    g.rot_quat = adam_vec4(g.rot_quat, grads.rot, s.rot_m, s.rot_v,
                           cfg.lr_rot, cfg.bias_correction1, cfg.bias_correction2,
                           cfg.beta1, cfg.beta2, cfg.eps);
    normalizeGaussian3D(g);

    float old_opacity_raw = g.opacity;
    g.opacity = adam_scalar(g.opacity, grads.opacity, s.opacity_m, s.opacity_v,
                            cfg.lr_opacity, cfg.bias_correction1, cfg.bias_correction2,
                            cfg.beta1, cfg.beta2, cfg.eps);
    if (cfg.w_opacity_entropy > 0.0)
    {
        float p = sigmoid(old_opacity_raw);
        if (p > ENTROPY_PROB_CUTOFF && p < 1.0 - ENTROPY_PROB_CUTOFF)
        {
            float inv_count = 1.0 / max(float(live_count), 1.0);
            float entropy = cfg.w_opacity_entropy * inv_count * (p * (1.0 - p) * -old_opacity_raw);
            g.opacity = decoupled_penalty(g.opacity, cfg.lr_opacity,
                entropy, s.opacity_v, cfg.bias_correction2, cfg.eps);
        }
    }

    g.sh0 = adam_vec3(g.sh0, g_color, s.color_m, s.color_v,
                      cfg.lr_color, cfg.bias_correction1, cfg.bias_correction2,
                      cfg.beta1, cfg.beta2, cfg.eps);

    gaussians[gid] = g;
    AdamState next_state = storeAdamMoments(s, adamRoundingSeed(gid, cfg.step));
#ifdef TRACK_OPACITY_MOMENT_AGE
    next_state.opacity_age = old_state.opacity_age + 1u;
#endif
    adam_state[gid] = next_state;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fusedBackwardStepAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform FusedAdamConfig cfg)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], cfg.max_splats);
    if (gid >= live) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;
    if (cfg.use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u) return;

    Gaussian3D g;
    MainGrads grads;
    float3 g_color;
    bool any_color;
    if (!runFusedCore(gid, 0u, gaussians, camera, seed_aos, filter_3D,
                      grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                      cfg, g, grads, g_color, any_color))
        return;
    float inv_pixels = 1.0 / max(cfg.pixels_per_step, 1.0);
    grads.mean *= inv_pixels;
    grads.log_scale *= inv_pixels;
    grads.rot *= inv_pixels;
    grads.opacity *= inv_pixels;
    g_color *= inv_pixels;
    if (hasBadMainGrad(grads, g_color)) return;
    finishAdamMain(gid, g, grads, g_color, live, gaussians, adam_state, cfg);
}

void applySHRestAdam(
    uint gid,
    uint active,
    uint active_coeffs,
    uint fu,
    uint pbase,
    uint rng,
    float inv_pixels,
    float3 dp_rest_d[SH_REST_COEFFS],
    inout float3 rest[SH_REST_COEFFS],
    uint packed_raw[SH_FEAT_UINTS_MAX],
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    FusedAdamConfig cfg)
{
#if defined(SH_ADAM_FP8)
    uint total_coeffs = cfg.rest_floats / 3u;
    uint exp_words = (active_coeffs + 3u) / 4u;
    float root_floor = sqrt(SH_V_FLOOR);
    float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
    float step_scale = cfg.lr_rest / cfg.bias_correction1;
    float om_b1 = 1.0 - cfg.beta1;
    float v_weight = (1.0 - cfg.beta2) * (1.0 / 3.0);
    [ForceUnroll]
    for (uint ew = 0u; ew < uint((SH_REST_COEFFS + 3) / 4); ++ew)
    {
        if (ew >= exp_words) break;
        uint prev_e = adam_rest[(total_coeffs + ew) * cfg.max_splats + gid];
        uint next_e = prev_e;
        [ForceUnroll]
        for (uint el = 0u; el < 4u; ++el)
        {
            uint k = ew * 4u + el;
            if (k >= uint(SH_REST_COEFFS) || k >= active_coeffs) break;
            float3 g3 = dp_rest_d[k] * inv_pixels;
            if (any(isnan(g3)) || any(isinf(g3))) continue;
            float3 m;
            float root_v;
            uint prev_w;
            loadRestFp8Moments(adam_rest, k, gid, cfg.max_splats, fp8UnpackExp(prev_e, el), m, root_v, prev_w);
            m = cfg.beta1 * m + om_b1 * g3;
            root_v = sqrt(cfg.beta2 * root_v * root_v + v_weight * dot(g3, g3));
            float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
            rest[k] -= (step_scale * inv_den) * m;
            int ne = storeRestFp8Moments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev_w);
            next_e = fp8PackExp(next_e, el, ne);
        }
        if (next_e != prev_e)
            adam_rest[(total_coeffs + ew) * cfg.max_splats + gid] = next_e;
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#elif defined(ADAM_MOMENTS_BF16) && defined(SH_ADAM_SHARED_V)
    float root_floor = sqrt(SH_V_FLOOR);
    float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
    float step_scale = cfg.lr_rest / cfg.bias_correction1;
    float om_b1 = 1.0 - cfg.beta1;
    float v_weight = (1.0 - cfg.beta2) * (1.0 / 3.0);
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k >= active_coeffs) break;
        float3 g3 = dp_rest_d[k] * inv_pixels;
        if (any(isnan(g3)) || any(isinf(g3))) continue;
        float3 m;
        float root_v;
        uint prev0, prev1;
        loadRestGroupMoments(adam_rest, k, gid, cfg.max_splats, m, root_v, prev0, prev1);
        m = cfg.beta1 * m + om_b1 * g3;
        root_v = sqrt(cfg.beta2 * root_v * root_v + v_weight * dot(g3, g3));
        float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
        rest[k] -= (step_scale * inv_den) * m;
        storeRestGroupMoments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev0, prev1);
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#elif defined(SH_REST_INT8)
    [ForceUnroll]
    for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
    {
        if (k >= active_coeffs) break;
        float3 g3 = dp_rest_d[k] * inv_pixels;
        if (any(isnan(g3)) || any(isinf(g3))) continue;
        float3 p = rest[k];
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            uint s = k * 3u + c;
            float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
            float m = mv.x, v = mv.y;
            float pc = adam_scalar(c == 0u ? p.x : (c == 1u ? p.y : p.z),
                                   c == 0u ? g3.x : (c == 1u ? g3.y : g3.z),
                                   m, v, cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                   cfg.beta1, cfg.beta2, cfg.eps);
            if (c == 0u) p.x = pc; else if (c == 1u) p.y = pc; else p.z = pc;
            storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
        }
        rest[k] = p;
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#else
    for (uint u = 0u; u < fu; ++u)
    {
        float2 p_pair = unpackHalf2x(packed_raw[u]);
        float p_out[2] = { p_pair.x, p_pair.y };
        [unroll]
        for (uint lane = 0u; lane < 2u; ++lane)
        {
            uint s = u * 2u + lane;
            if (s >= active) break;
            uint k = min(s / 3u, uint(SH_REST_COEFFS) - 1u);
            uint c = s % 3u;
            float3 vk = dp_rest_d[k];
            float raw_g = (c == 0u) ? vk.x : (c == 1u ? vk.y : vk.z);
            float gf = raw_g * inv_pixels;
            if (isnan(gf) || isinf(gf)) continue;
            float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
            float m = mv.x;
            float v = mv.y;
            p_out[lane] = adam_scalar((lane == 0u) ? p_pair.x : p_pair.y, gf, m, v,
                                      cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                      cfg.beta1, cfg.beta2, cfg.eps);
            storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
        }
        uint packed_out = packHalf2x(p_out[0], p_out[1]);
        if (packed_out != packed_raw[u])
            features_rest[pbase + u] = packed_out;
    }
#endif
}

void decaySHRestAdam(
    uint gid,
    uint active,
    uint fu,
    uint pbase,
    uint rng,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    FusedAdamConfig cfg)
{
#if defined(SH_ADAM_FP8)
    uint total_coeffs = cfg.rest_floats / 3u;
    uint active_coeffs = active / 3u;
    uint n_coeffs = min(total_coeffs, active_coeffs);
    uint exp_words = (active_coeffs + 3u) / 4u;
    float root_floor = sqrt(SH_V_FLOOR);
    float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
    float step_scale = cfg.lr_rest / cfg.bias_correction1;
    float sqrt_b2 = sqrt(cfg.beta2);
#if defined(SH_REST_INT8)
    for (uint ew = 0u; ew < exp_words; ++ew)
    {
        uint prev_e = adam_rest[(total_coeffs + ew) * cfg.max_splats + gid];
        uint next_e = prev_e;
        for (uint el = 0u; el < 4u; ++el)
        {
            uint k = ew * 4u + el;
            if (k >= n_coeffs) break;
            uint prev_raw = features_rest[pbase + k];
            float3 rk = unpackShInt8(prev_raw);
            float3 m;
            float root_v;
            uint prev_w;
            loadRestFp8Moments(adam_rest, k, gid, cfg.max_splats, fp8UnpackExp(prev_e, el), m, root_v, prev_w);
            m *= cfg.beta1;
            root_v *= sqrt_b2;
            float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
            rk -= (step_scale * inv_den) * m;
            int ne = storeRestFp8Moments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev_w);
            next_e = fp8PackExp(next_e, el, ne);
            uint packed_out = packShInt8(rk, nextRoundingNoise(rng));
            if (packed_out != prev_raw)
                features_rest[pbase + k] = packed_out;
        }
        if (next_e != prev_e)
            adam_rest[(total_coeffs + ew) * cfg.max_splats + gid] = next_e;
    }
#else
    uint packed_raw[SH_FEAT_UINTS_MAX];
    float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
    for (uint ew = 0u; ew < exp_words; ++ew)
    {
        uint prev_e = adam_rest[(total_coeffs + ew) * cfg.max_splats + gid];
        uint next_e = prev_e;
        [ForceUnroll]
        for (uint el = 0u; el < 4u; ++el)
        {
            uint k = ew * 4u + el;
            if (k >= active_coeffs) break;
            float3 m;
            float root_v;
            uint prev_w;
            loadRestFp8Moments(adam_rest, k, gid, cfg.max_splats, fp8UnpackExp(prev_e, el), m, root_v, prev_w);
            m *= cfg.beta1;
            root_v *= sqrt_b2;
            float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
            rest[k] -= (step_scale * inv_den) * m;
            int ne = storeRestFp8Moments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev_w);
            next_e = fp8PackExp(next_e, el, ne);
        }
        if (next_e != prev_e)
            adam_rest[(total_coeffs + ew) * cfg.max_splats + gid] = next_e;
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#endif
#elif defined(ADAM_MOMENTS_BF16) && defined(SH_ADAM_SHARED_V)
    float root_floor = sqrt(SH_V_FLOOR);
    float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
    float step_scale = cfg.lr_rest / cfg.bias_correction1;
    float sqrt_b2 = sqrt(cfg.beta2);
    uint active_coeffs = active / 3u;
    uint packed_raw[SH_FEAT_UINTS_MAX];
    float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
    for (uint k = 0u; k < active_coeffs; ++k)
    {
        float3 m;
        float root_v;
        uint prev0, prev1;
        loadRestGroupMoments(adam_rest, k, gid, cfg.max_splats, m, root_v, prev0, prev1);
        m *= cfg.beta1;
        root_v *= sqrt_b2;
        float inv_den = 1.0 / (root_v * inv_bc2_sqrt + cfg.eps);
        rest[k] -= (step_scale * inv_den) * m;
        storeRestGroupMoments(adam_rest, k, gid, cfg.max_splats, m, max(root_v, root_floor), rng, prev0, prev1);
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#elif defined(SH_REST_INT8)
    uint active_coeffs = active / 3u;
    uint packed_raw[SH_FEAT_UINTS_MAX];
    float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
    for (uint k = 0u; k < active_coeffs; ++k)
    {
        float3 p = rest[k];
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            uint s = k * 3u + c;
            float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
            float m = mv.x, v = mv.y;
            float pc = adam_scalar(c == 0u ? p.x : (c == 1u ? p.y : p.z), 0.0,
                                   m, v, cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                   cfg.beta1, cfg.beta2, cfg.eps);
            if (c == 0u) p.x = pc; else if (c == 1u) p.y = pc; else p.z = pc;
            storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
        }
        rest[k] = p;
    }
    writeSHRestActive(features_rest, pbase, active, fu, rest, packed_raw, rng);
#else
    for (uint u = 0u; u < fu; ++u)
    {
        uint prev_packed = features_rest[pbase + u];
        float2 p_pair = unpackHalf2x(prev_packed);
        float p_out[2] = { p_pair.x, p_pair.y };
        [unroll]
        for (uint lane = 0u; lane < 2u; ++lane)
        {
            uint s = u * 2u + lane;
            if (s >= active) break;
            float2 mv = loadRestMoments(adam_rest, s, gid, cfg.max_splats);
            float m = mv.x;
            float v = mv.y;
            p_out[lane] = adam_scalar((lane == 0u) ? p_pair.x : p_pair.y, 0.0, m, v,
                                      cfg.lr_rest, cfg.bias_correction1, cfg.bias_correction2,
                                      cfg.beta1, cfg.beta2, cfg.eps);
            storeRestMoments(adam_rest, s, gid, cfg.max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
        }
        uint packed_out = packHalf2x(p_out[0], p_out[1]);
        if (packed_out != prev_packed)
            features_rest[pbase + u] = packed_out;
    }
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fusedBackwardStepAdamSH(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    uniform FusedAdamConfig cfg)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], cfg.max_splats);
    if (gid >= live) return;
    if (cluster_visible[gid / CLUSTER_SIZE] == 0u) return;
    if (cfg.use_active_bits != 0u && ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) == 0u) return;

    Gaussian3D g;
    MainGrads grads;
    float3 g_color;
    bool any_color;
    if (!runFusedCore(gid, 0u, gaussians, camera, seed_aos, filter_3D,
                      grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                      cfg, g, grads, g_color, any_color))
        return;

    uint active = min(cfg.active_rest_floats, cfg.rest_floats);
    uint fu = shRestUints(active);
    uint pbase = gid * shRestUints(cfg.rest_floats);
    uint rng = adamRoundingSeed(gid, cfg.step);
    float inv_pixels = 1.0 / max(cfg.pixels_per_step, 1.0);

    if (any_color)
    {
        float3 cam = cameraCenterWorld(camera[0].view_matrix);
        int deg = int(cfg.active_sh_degree);
        uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
#if defined(SH_REST_INT8) && defined(SH_ADAM_FP8)
        uint n_coeffs = min(cfg.rest_floats / 3u, active_coeffs);
        uint total_coeffs = cfg.rest_floats / 3u;
        float3 dir; float inv_r;
        shUnitDir(g.mean, cam, dir, inv_r);
        float3 rgb_raw = shEvalRawStream(g.sh0, dir, n_coeffs, pbase, features_rest);
        float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                             rgb_raw.y > 0.0 ? 1.0 : 0.0,
                             rgb_raw.z > 0.0 ? 1.0 : 0.0);
        float3 seed = (g_color / SH_C0) * mask;
        if (active_coeffs > 0u)
            grads.mean += shMeanGradStream(seed, dir, inv_r, n_coeffs, pbase, features_rest);
        g_color *= mask;

        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color *= inv_pixels;
        if (hasBadMainGrad(grads, g_color)) return;

        if (active_coeffs > 0u)
        {
            uint exp_words = (active_coeffs + 3u) / 4u;
            float root_floor = sqrt(SH_V_FLOOR);
            float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
            float step_scale = cfg.lr_rest / cfg.bias_correction1;
            float om_b1 = 1.0 - cfg.beta1;
            float v_weight = (1.0 - cfg.beta2) * (1.0 / 3.0);
            for (uint ew = 0u; ew < exp_words; ++ew)
            {
                uint prev_e = adam_rest[(total_coeffs + ew) * cfg.max_splats + gid];
                uint next_e = prev_e;
                for (uint el = 0u; el < 4u; ++el)
                {
                    uint k = ew * 4u + el;
                    if (k >= n_coeffs) break;
                    float3 g3 = (shBasisAt(k, dir) * seed) * inv_pixels;
                    updateShCoeffFp8Int8(gid, k, el, prev_e, next_e, pbase, g3,
                                         om_b1, v_weight, inv_bc2_sqrt, step_scale, root_floor,
                                         rng, features_rest, adam_rest, cfg);
                }
                if (next_e != prev_e)
                    adam_rest[(total_coeffs + ew) * cfg.max_splats + gid] = next_e;
            }
        }
#else
        uint packed_raw[SH_FEAT_UINTS_MAX];
        float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
        float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam, deg);
        float3 mask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                             rgb_raw.y > 0.0 ? 1.0 : 0.0,
                             rgb_raw.z > 0.0 ? 1.0 : 0.0);
        float3 seed = (g_color / SH_C0) * mask;
        var dp_rest = diffPair(rest);
        var dp_mean = diffPair(g.mean);
        if (deg > 0)
        {
            bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam, deg, seed);
            grads.mean += dp_mean.d;
        }
        g_color *= mask;

        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color *= inv_pixels;
        if (hasBadMainGrad(grads, g_color)) return;

        applySHRestAdam(gid, active, active_coeffs, fu, pbase, rng, inv_pixels,
                        dp_rest.d, rest, packed_raw, features_rest, adam_rest, cfg);
#endif
    }
    else
    {
        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color *= inv_pixels;
        if (hasBadMainGrad(grads, g_color)) return;

        if (cfg.sparse_adam == 0u && active > 0u)
            decaySHRestAdam(gid, active, fu, pbase, rng, features_rest, adam_rest, cfg);
    }

    finishAdamMain(gid, g, grads, g_color, live, gaussians, adam_state, cfg);
}

// Deferred multi-view SH batch step (B in 2..4). The sequential path consumes color seeds (planes [0..8]),
// visibility mask (plane [9]), and float32 geometry grads (planes [10..20]) from batch_scratch,
// plus last view's seed_aos directly. The batched path reads every seed slice directly.
// Both update features_rest and adam_rest once per batch.
// The split path saves views 0 and 1 in scratch. View 2 is always the
// first local color in the second pair. Keep every register index static.
float3 batchColor<let DIRECT_SEEDS : bool>(
    uint gid, uint capacity, uint prior_views, uint v, float3 previous_colors[3],
    RWStructuredBuffer<uint> batch_scratch)
{
    if (DIRECT_SEEDS)
    {
        if (prior_views == 0u) return previous_colors[min(v, 2u)];
        if (v == 2u) return previous_colors[0];
    }
    uint cp = 3u * v * capacity + gid;
    return float3(asfloat(batch_scratch[cp]),
                  asfloat(batch_scratch[cp + capacity]),
                  asfloat(batch_scratch[cp + 2u * capacity]));
}

groupshared float gs_pc[9][256];

float3 batchColorScalar<let DIRECT_SEEDS : bool>(
    uint gid, uint tid, uint capacity, uint prior_views, uint v,
    RWStructuredBuffer<uint> batch_scratch)
{
    if (DIRECT_SEEDS)
    {
        if (prior_views == 0u)
        {
            uint s = min(v, 2u) * 3u;
            return float3(gs_pc[s][tid], gs_pc[s + 1u][tid], gs_pc[s + 2u][tid]);
        }
        if (v == 2u)
            return float3(gs_pc[0][tid], gs_pc[1][tid], gs_pc[2][tid]);
    }
    uint cp = 3u * v * capacity + gid;
    return float3(asfloat(batch_scratch[cp]),
                  asfloat(batch_scratch[cp + capacity]),
                  asfloat(batch_scratch[cp + 2u * capacity]));
}

void batchAdam<let SEED_VIEWS : uint, let STORE_PAIR : bool>(
    uint3 dtid,
    uint3 gtid,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float> seed_aos,
    StructuredBuffer<float> filter_3D,
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    RWStructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    RWStructuredBuffer<uint> batch_scratch,
    StructuredBuffer<uint> cluster_visible,
    StructuredBuffer<uint> active_bits,
    FusedAdamConfig cfg,
    float4 cam_center_0,
    float4 cam_center_1,
    float4 cam_center_2,
    uint prev_views)
{
    uint gid = dtid.x;
    uint tid = gtid.x;
    uint live = min(num_gaussians_counter[0], cfg.max_splats);
    if (gid >= live) return;

    Gaussian3D g = (Gaussian3D)0;
    MainGrads grads = (MainGrads)0;
    float3 g_color = float3(0.0);
    bool any_color = false;
    bool loaded = false;
    uint vmask = 0u;
    const bool DIRECT_SEEDS = SEED_VIEWS != 0u;
    uint prior_views = SEED_VIEWS == 2u && prev_views == 3u ? 2u : 0u;
    if (!DIRECT_SEEDS || prior_views != 0u)
        vmask = batch_scratch[9u * cfg.max_splats + gid];
    if (DIRECT_SEEDS)
    {
        // Each view owns a whole seed slice. Consume it once, including auxiliary
        // tracking, so the next batch can reuse the slices without clearing them.
        uint words = (cfg.max_splats + 31u) / 32u;
        for (uint v = 0u; v < SEED_VIEWS; ++v)
        {
            if (v > prev_views) continue;
            uint word = active_bits[v * words + (gid >> 5u)];
            if (((word >> (gid & 31u)) & 1u) == 0u) continue;
            float3 color;
            bool has_color;
            if (runFusedCoreAccum(gid, v, gaussians, camera, seed_aos, filter_3D,
                                  grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                                  cfg, grads, color, has_color))
            {
                loaded = true;
                if (!STORE_PAIR && v + prior_views == prev_views)
                {
                    g_color = color;
                    any_color = has_color;
                }
                else if (v < 3u && has_color)
                {
                    gs_pc[v * 3u][tid] = color.x;
                    gs_pc[v * 3u + 1u][tid] = color.y;
                    gs_pc[v * 3u + 2u][tid] = color.z;
                    vmask |= 1u << (v + prior_views);
                }
            }
        }
        if (STORE_PAIR)
        {
            // Stash the first pair before binning overwrites its two seed slices.
            // A zero mask invalidates stale planes from a previous batch.
            if (loaded) vmask |= 0x10u;
            batch_scratch[9u * cfg.max_splats + gid] = vmask;
            for (uint v = 0u; v < 2u; ++v)
            {
                if ((vmask & (1u << v)) == 0u) continue;
                uint cp = 3u * v * cfg.max_splats + gid;
                batch_scratch[cp] = asuint(gs_pc[v * 3u][tid]);
                batch_scratch[cp + cfg.max_splats] = asuint(gs_pc[v * 3u + 1u][tid]);
                batch_scratch[cp + 2u * cfg.max_splats] = asuint(gs_pc[v * 3u + 2u][tid]);
            }
            if (loaded)
            {
                uint gp = 10u * cfg.max_splats + gid;
                batch_scratch[gp + 0u * cfg.max_splats] = asuint(grads.mean.x);
                batch_scratch[gp + 1u * cfg.max_splats] = asuint(grads.mean.y);
                batch_scratch[gp + 2u * cfg.max_splats] = asuint(grads.mean.z);
                batch_scratch[gp + 3u * cfg.max_splats] = asuint(grads.log_scale.x);
                batch_scratch[gp + 4u * cfg.max_splats] = asuint(grads.log_scale.y);
                batch_scratch[gp + 5u * cfg.max_splats] = asuint(grads.log_scale.z);
                batch_scratch[gp + 6u * cfg.max_splats] = asuint(grads.rot.x);
                batch_scratch[gp + 7u * cfg.max_splats] = asuint(grads.rot.y);
                batch_scratch[gp + 8u * cfg.max_splats] = asuint(grads.rot.z);
                batch_scratch[gp + 9u * cfg.max_splats] = asuint(grads.rot.w);
                batch_scratch[gp + 10u * cfg.max_splats] = asuint(grads.opacity);
            }
            return;
        }
        if (!loaded && cfg.sparse_adam != 0u && vmask == 0u) return;
        g = gaussians[gid];
    }
    else
    {
        bool cur_active = (cluster_visible[gid / CLUSTER_SIZE] != 0u)
            && (cfg.use_active_bits == 0u || ((active_bits[gid >> 5u] >> (gid & 31u)) & 1u) != 0u);
        if (cfg.sparse_adam != 0u && vmask == 0u && !cur_active) return;

        if (cur_active)
        {
            FusedAdamConfig core_cfg = cfg;
            // Force load if earlier views accumulated into this splat even if last view has zero seed.
            if (vmask != 0u) core_cfg.sparse_adam = 0u;
            loaded = runFusedCore(gid, 0u, gaussians, camera, seed_aos, filter_3D,
                                  grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,
                                  core_cfg, g, grads, g_color, any_color);
            if (!loaded && vmask == 0u) return;
        }
        if (!loaded)
            g = gaussians[gid];
    }
    if ((vmask & 0x70u) != 0u)
    {
        uint gp = 10u * cfg.max_splats + gid;
        grads.mean += float3(
            asfloat(batch_scratch[gp + 0u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 1u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 2u * cfg.max_splats]));
        grads.log_scale += float3(
            asfloat(batch_scratch[gp + 3u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 4u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 5u * cfg.max_splats]));
        grads.rot += float4(
            asfloat(batch_scratch[gp + 6u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 7u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 8u * cfg.max_splats]),
            asfloat(batch_scratch[gp + 9u * cfg.max_splats]));
        grads.opacity += asfloat(batch_scratch[gp + 10u * cfg.max_splats]);
    }

    uint color_mask = (vmask & 0x7u) | (any_color ? (1u << prev_views) : 0u);
    uint active = min(cfg.active_rest_floats, cfg.rest_floats);
    uint fu = shRestUints(active);
    uint pbase = gid * shRestUints(cfg.rest_floats);
    uint rng = adamRoundingSeed(gid, cfg.step);
    float inv_pixels = 1.0 / max(cfg.pixels_per_step, 1.0);

    if (color_mask != 0u)
    {
        int deg = int(cfg.active_sh_degree);
        uint active_coeffs = uint((deg + 1) * (deg + 1) - 1);
        float3 g_color_sum = float3(0.0);

        if (deg > 0)
        {
#if defined(SH_REST_INT8) && defined(SH_ADAM_FP8)
            uint n_coeffs = min(cfg.rest_floats / 3u, active_coeffs);
            uint total_coeffs = cfg.rest_floats / 3u;
            uint cmask_bits = 0u;
            // Stream SH coeffs per view (60 B stays hot in L1) to avoid keeping
            // rest[15], dp_rest_sum[15], and packed_raw[23] live across all views.
            float3 d0 = float3(0.0), d1 = float3(0.0), d2 = float3(0.0), d3 = float3(0.0);
            for (uint v = 0u; v < 4u; ++v)
            {
                if (((color_mask >> v) & 1u) == 0u) continue;
                float3 gc_v;
                float3 cam_v;
                if (v == prev_views)
                {
                    gc_v = g_color;
                    cam_v = cameraCenterWorld(camera[DIRECT_SEEDS ? prev_views - prior_views : 0u].view_matrix);
                }
                else
                {
                    gc_v = batchColorScalar<DIRECT_SEEDS>(
                        gid, tid, cfg.max_splats, prior_views, v, batch_scratch);
                    cam_v = (v == 0u) ? cam_center_0.xyz
                          : (v == 1u) ? cam_center_1.xyz : cam_center_2.xyz;
                }
                float3 dir_v; float inv_r_v;
                shUnitDir(g.mean, cam_v, dir_v, inv_r_v);
                if (v == 0u) d0 = dir_v; else if (v == 1u) d1 = dir_v; else if (v == 2u) d2 = dir_v; else d3 = dir_v;
                float3 rgb_raw = shEvalRawStream(g.sh0, dir_v, n_coeffs, pbase, features_rest);
                uint mb = (rgb_raw.x > 0.0 ? 1u : 0u)
                        | (rgb_raw.y > 0.0 ? 2u : 0u)
                        | (rgb_raw.z > 0.0 ? 4u : 0u);
                cmask_bits |= mb << (v * 3u);
                float3 cmask = float3((mb & 1u) != 0u ? 1.0 : 0.0,
                                      (mb & 2u) != 0u ? 1.0 : 0.0,
                                      (mb & 4u) != 0u ? 1.0 : 0.0);
                float3 seed = (gc_v / SH_C0) * cmask;
                g_color_sum += gc_v * cmask;
                grads.mean += shMeanGradStream(seed, dir_v, inv_r_v, n_coeffs, pbase, features_rest);
            }

            float3 g_color_avg = g_color_sum * inv_pixels;
            grads.mean *= inv_pixels;
            grads.log_scale *= inv_pixels;
            grads.rot *= inv_pixels;
            grads.opacity *= inv_pixels;
            if (hasBadMainGrad(grads, g_color_avg)) return;

            uint exp_words = (active_coeffs + 3u) / 4u;
            float root_floor = sqrt(SH_V_FLOOR);
            float inv_bc2_sqrt = 1.0 / sqrt(cfg.bias_correction2);
            float step_scale = cfg.lr_rest / cfg.bias_correction1;
            float om_b1 = 1.0 - cfg.beta1;
            float v_weight = (1.0 - cfg.beta2) * (1.0 / 3.0);
            for (uint ew = 0u; ew < exp_words; ++ew)
            {
                uint prev_e = adam_rest[(total_coeffs + ew) * cfg.max_splats + gid];
                uint next_e = prev_e;
                for (uint el = 0u; el < 4u; ++el)
                {
                    uint k = ew * 4u + el;
                    if (k >= n_coeffs) break;
                    float3 g3_sum = float3(0.0);
                    for (uint v = 0u; v < 4u; ++v)
                    {
                        if (((color_mask >> v) & 1u) == 0u) continue;
                        uint mb = (cmask_bits >> (v * 3u)) & 7u;
                        if (mb == 0u) continue;
                        float3 gc_v = (v == prev_views)
                            ? g_color
                            : batchColorScalar<DIRECT_SEEDS>(
                                gid, tid, cfg.max_splats, prior_views, v, batch_scratch);
                        float3 dir_v = (v == 0u) ? d0 : ((v == 1u) ? d1 : ((v == 2u) ? d2 : d3));
                        float3 cmask = float3((mb & 1u) != 0u ? 1.0 : 0.0,
                                              (mb & 2u) != 0u ? 1.0 : 0.0,
                                              (mb & 4u) != 0u ? 1.0 : 0.0);
                        g3_sum += shBasisAt(k, dir_v) * ((gc_v / SH_C0) * cmask);
                    }
                    updateShCoeffFp8Int8(gid, k, el, prev_e, next_e, pbase,
                                         g3_sum * inv_pixels, om_b1, v_weight, inv_bc2_sqrt,
                                         step_scale, root_floor, rng, features_rest, adam_rest, cfg);
                }
                if (next_e != prev_e)
                    adam_rest[(total_coeffs + ew) * cfg.max_splats + gid] = next_e;
            }
            g_color = g_color_avg;
#else
            uint packed_raw[SH_FEAT_UINTS_MAX];
            float3 rest[SH_REST_COEFFS] = loadSHRestActiveRW(features_rest, gid, cfg.rest_floats, active_coeffs, packed_raw);
            float3 dp_rest_sum[SH_REST_COEFFS];
            [ForceUnroll]
            for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
                dp_rest_sum[k] = float3(0.0);

            [ForceUnroll]
            for (uint v = 0u; v < 4u; ++v)
            {
                if (((color_mask >> v) & 1u) == 0u) continue;
                float3 gc_v;
                float3 cam_v;
                if (v == prev_views)
                {
                    gc_v = g_color;
                    cam_v = cameraCenterWorld(camera[DIRECT_SEEDS ? prev_views - prior_views : 0u].view_matrix);
                }
                else
                {
                    gc_v = batchColorScalar<DIRECT_SEEDS>(
                        gid, tid, cfg.max_splats, prior_views, v, batch_scratch);
                    cam_v = (v == 0u) ? cam_center_0.xyz
                          : (v == 1u) ? cam_center_1.xyz : cam_center_2.xyz;
                }
                float3 rgb_raw = shColorFromMean(g.sh0, rest, g.mean, cam_v, deg);
                float3 cmask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                                      rgb_raw.y > 0.0 ? 1.0 : 0.0,
                                      rgb_raw.z > 0.0 ? 1.0 : 0.0);
                float3 seed = (gc_v / SH_C0) * cmask;
                g_color_sum += gc_v * cmask;
                var dp_rest = diffPair(rest);
                var dp_mean = diffPair(g.mean);
                bwd_diff(shColorFromMean)(g.sh0, dp_rest, dp_mean, cam_v, deg, seed);
                grads.mean += dp_mean.d;
                [ForceUnroll]
                for (uint k = 0u; k < uint(SH_REST_COEFFS); ++k)
                    if (k < active_coeffs) dp_rest_sum[k] += dp_rest.d[k];
            }

            g_color = g_color_sum * inv_pixels;
            grads.mean *= inv_pixels;
            grads.log_scale *= inv_pixels;
            grads.rot *= inv_pixels;
            grads.opacity *= inv_pixels;
            if (hasBadMainGrad(grads, g_color)) return;

            applySHRestAdam(gid, active, active_coeffs, fu, pbase, rng, inv_pixels,
                            dp_rest_sum, rest, packed_raw, features_rest, adam_rest, cfg);
#endif
        }
        else
        {
            float3 rgb_raw = 0.5 + SH_C0 * g.sh0;
            float3 cmask = float3(rgb_raw.x > 0.0 ? 1.0 : 0.0,
                                  rgb_raw.y > 0.0 ? 1.0 : 0.0,
                                  rgb_raw.z > 0.0 ? 1.0 : 0.0);
            [ForceUnroll]
            for (uint v = 0u; v < 4u; ++v)
            {
                if (((color_mask >> v) & 1u) == 0u) continue;
                float3 gc_v;
                if (v == prev_views)
                    gc_v = g_color;
                else
                {
                    gc_v = batchColorScalar<DIRECT_SEEDS>(
                        gid, tid, cfg.max_splats, prior_views, v, batch_scratch);
                }
                g_color_sum += gc_v * cmask;
            }
            g_color = g_color_sum * inv_pixels;
            grads.mean *= inv_pixels;
            grads.log_scale *= inv_pixels;
            grads.rot *= inv_pixels;
            grads.opacity *= inv_pixels;
            if (hasBadMainGrad(grads, g_color)) return;
        }
    }
    else
    {
        grads.mean *= inv_pixels;
        grads.log_scale *= inv_pixels;
        grads.rot *= inv_pixels;
        grads.opacity *= inv_pixels;
        g_color = float3(0.0);
        if (hasBadMainGrad(grads, g_color)) return;

        if (cfg.sparse_adam == 0u && active > 0u)
            decaySHRestAdam(gid, active, fu, pbase, rng, features_rest, adam_rest, cfg);
    }

    finishAdamMain(gid, g, grads, g_color, live, gaussians, adam_state, cfg);
}

#define BATCH_ADAM_ENTRY(NAME, SEEDS, STORE)                                                                    \
[shader("compute")]                                                                                             \
[numthreads(256, 1, 1)]                                                                                         \
void NAME(                                                                                                      \
    uint3 dtid: SV_DispatchThreadID,                                                                            \
    uint3 gtid: SV_GroupThreadID,                                                                               \
    RWStructuredBuffer<Gaussian3D> gaussians,                                                                   \
    RWStructuredBuffer<AdamState> adam_state,                                                                   \
    RWStructuredBuffer<uint> features_rest,                                                                     \
    RWStructuredBuffer<uint> adam_rest,                                                                         \
    StructuredBuffer<uint> num_gaussians_counter,                                                               \
    StructuredBuffer<CameraData> camera,                                                                        \
    RWStructuredBuffer<float> seed_aos,                                                                         \
    StructuredBuffer<float> filter_3D,                                                                          \
    RWStructuredBuffer<fixed_t> grad_mean_2d_mag_accum,                                                         \
    RWStructuredBuffer<uint> visibility_count_accum,                                                            \
    RWStructuredBuffer<fixed_t> blend_weight_accum,                                                             \
    RWStructuredBuffer<uint> batch_scratch,                                                                     \
    StructuredBuffer<uint> cluster_visible,                                                                     \
    StructuredBuffer<uint> active_bits,                                                                         \
    uniform FusedAdamConfig cfg,                                                                                \
    uniform float4 cam_center_0,                                                                                \
    uniform float4 cam_center_1,                                                                                \
    uniform float4 cam_center_2,                                                                                \
    uniform uint prev_views)                                                                                    \
{                                                                                                               \
    batchAdam<SEEDS, STORE>(                                                                                    \
        dtid, gtid, gaussians, adam_state, features_rest, adam_rest, num_gaussians_counter,                     \
        camera, seed_aos, filter_3D, grad_mean_2d_mag_accum, visibility_count_accum, blend_weight_accum,        \
        batch_scratch, cluster_visible, active_bits, cfg, cam_center_0, cam_center_1, cam_center_2, prev_views);\
}

BATCH_ADAM_ENTRY(fusedBatchStepAdamSH, 0u, false)
BATCH_ADAM_ENTRY(directBatchStepAdamSH, 4u, false)
BATCH_ADAM_ENTRY(pairBatchStepAdamSH, 2u, false)
BATCH_ADAM_ENTRY(deferPairSH, 2u, true)
