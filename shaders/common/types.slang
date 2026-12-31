// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Shared type definitions.

#ifndef TRAINER_TYPES_SLANG
#define TRAINER_TYPES_SLANG

#include "camera.slang"
#include "half_pack.slang"
#if defined(COMPACT_BLEND) && defined(SPLAT_KERNEL)
#if SPLAT_KERNEL != 0
#error COMPACT_BLEND requires Gaussian splats
#endif
#endif
#include "fixed_point.slang"
#include "primitives/gaussian/types.slang"

struct Projected2DGaussian
{
    float2 mean;            // screen-space center (in pixels)
    float3 cov2d;           // 2x2 covariance packed as (cov_00, cov_01, cov_11)
    float depth_vs;         // view-space depth (positive-z is forward in our convention)
    float opacity_compensation; // Mip-Splatting alpha factor coef3d*coef2d (1.0 when off)
};

// Per-view splat record the blend passes gather, precomputed once by bin_count (and sh_forward for
// color) so the per-pixel loops evaluate only a quadratic form and one exp.
struct BlendData
{
    float2 mean;            // == Projected2DGaussian.mean
    float3 conic;           // conicFromCov(Projected2DGaussian.cov2d)
    float  amplitude;       // splatAmplitude(opacity logit, Mip compensation)
#ifdef COMPACT_BLEND
    uint rg;
    uint b_pad;

    [mutating]
    void setColor(float3 rgb)
    {
        rg = packHalf2x(rgb.x, rgb.y);
        b_pad = packHalf2x(rgb.z, 0.0);
    }
    float3 getColor() { return float3(unpackHalf2x(rg), unpackHalf2x(b_pad).x); }
    float getOpacity() { return 0.0; }
    [mutating]
    void setOpacity(float logit) {}
#else
    float3 color;
    float opacity;  // pre-sigmoid logit, used by opaque_core

    [mutating]
    void setColor(float3 rgb) { color = rgb; }
    float3 getColor() { return color; }
    float getOpacity() { return opacity; }
    [mutating]
    void setOpacity(float logit) { opacity = logit; }
#endif
};

#endif // TRAINER_TYPES_SLANG
