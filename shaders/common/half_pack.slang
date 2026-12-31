// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// fp16 pairs packed into uint32 for the SH buffers, so no 16-bit-storage extension is needed.
// features_rest / features_rest_grad pack each gaussian's scalar stream two per uint.

#ifndef TRAINER_HALF_PACK_SLANG
#define TRAINER_HALF_PACK_SLANG

uint packHalf2x(float a, float b)
{
    return (f32tof16(a) & 0xFFFFu) | (f32tof16(b) << 16u);
}

float2 unpackHalf2x(uint packed)
{
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16u));
}

// uints per gaussian for a 2-per-uint packed scalar stream of `rest_floats` (features_rest_grad, fp16 features_rest).
uint halfFeatUints(uint rest_floats)
{
    return (rest_floats + 1u) / 2u;
}

// uints per gaussian for features_rest storage:
// - SH_REST_INT8: one uint per RGB coeff holding (int8 r, int8 g, int8 b, int8 exp).
// - default: two fp16 scalars per uint.
uint shRestUints(uint rest_floats)
{
#if defined(SH_REST_INT8)
    return rest_floats / 3u;
#else
    return halfFeatUints(rest_floats);
#endif
}

float3 unpackShInt8(uint raw)
{
    int e = max(int(raw) >> 24, -126);
    float scale = asfloat(uint((127 + e) << 23));
    return float3(
        float(int(raw << 24u) >> 24),
        float(int(raw << 16u) >> 24),
        float(int(raw << 8u) >> 24)) * scale;
}

uint packShInt8(float3 c, uint noise)
{
    float amax = max(abs(c.x), max(abs(c.y), abs(c.z)));
    if (amax == 0.0) return 0u;
    int e = clamp(int(asuint(amax) >> 23u) - 127 - 6, -126, 120);
    float inv_scale = asfloat(uint((127 - e) << 23));
    float3 u = float3(
        float(noise & 0xFFu),
        float((noise >> 8u) & 0xFFu),
        float((noise >> 16u) & 0xFFu)) * (1.0 / 256.0);
    int3 q = clamp(int3(floor(c * inv_scale + u)), int3(-127), int3(127));
    return uint(q.x & 0xFF)
         | (uint(q.y & 0xFF) << 8u)
         | (uint(q.z & 0xFF) << 16u)
         | (uint(e & 0xFF) << 24u);
}

// Scalar `s` of the packed gaussian block starting at uint `base`.
float readHalfScalar(StructuredBuffer<uint> buf, uint base, uint s)
{
    uint u = buf[base + s / 2u];
    return (s & 1u) != 0u ? f16tof32(u >> 16u) : f16tof32(u & 0xFFFFu);
}

#endif // TRAINER_HALF_PACK_SLANG
