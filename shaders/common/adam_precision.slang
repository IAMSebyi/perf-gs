// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Adam moment storage: float32, or bf16 under ADAM_MOMENTS_BF16 (one uint: m low half, v high half).
// bf16 keeps float32's exponent range, so the ~1e-12 SH-rest v stays representable (fp16 underflows).

#ifndef TRAINER_ADAM_PRECISION_SLANG
#define TRAINER_ADAM_PRECISION_SLANG

#if defined(ADAM_MOMENTS_BF16)
static const uint SH_MOMENT_WORDS = 1u;
#else
static const uint SH_MOMENT_WORDS = 2u;
#endif

// One SH-rest coefficient's moments; the host sizes adam_rest from this struct's reflected stride.
struct ShRestMoments
{
    uint words[SH_MOMENT_WORDS];
};

uint adamRoundingSeed(uint idx, uint step)
{
    return (idx * 0x9E3779B9u) ^ (step * 0x85EBCA6Bu);
}

// PCG hash: 32 fresh random bits per call.
uint nextRoundingNoise(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float  bf16Lo(uint  p) { return asfloat(p << 16u); }
float3 bf16Lo(uint3 p) { return asfloat(p << 16u); }
float4 bf16Lo(uint4 p) { return asfloat(p << 16u); }
float  bf16Hi(uint  p) { return asfloat(p & 0xFFFF0000u); }
float3 bf16Hi(uint3 p) { return asfloat(p & 0xFFFF0000u); }
float4 bf16Hi(uint4 p) { return asfloat(p & 0xFFFF0000u); }

// Stochastic rounding: add 16 random bits below the kept mantissa, then truncate (exact bf16 is kept).
// Round-to-nearest would freeze v: its per-step EMA change (0.1%) is below half a bf16 ulp (0.4%).
uint packBf16(float lo, float hi, inout uint rng)
{
    uint noise = nextRoundingNoise(rng);
    return ((asuint(lo) + (noise & 0xFFFFu)) >> 16u)
         | ((asuint(hi) + (noise >> 16u)) & 0xFFFF0000u);
}

uint3 packBf16(float3 lo, float3 hi, inout uint rng)
{
    uint3 p;
    p.x = packBf16(lo.x, hi.x, rng);
    p.y = packBf16(lo.y, hi.y, rng);
    p.z = packBf16(lo.z, hi.z, rng);
    return p;
}

uint4 packBf16(float4 lo, float4 hi, inout uint rng)
{
    uint4 p;
    p.x = packBf16(lo.x, hi.x, rng);
    p.y = packBf16(lo.y, hi.y, rng);
    p.z = packBf16(lo.z, hi.z, rng);
    p.w = packBf16(lo.w, hi.w, rng);
    return p;
}

// SH-rest moments are SoA planes of max_splats words; coefficient s owns
// planes [s * SH_MOMENT_WORDS, (s + 1) * SH_MOMENT_WORDS).
// Under SH_ADAM_FP8, each 3-channel RGB coeff k stores (m.r, m.g, m.b, root_v) as 4 FloatE4M3 bytes
// in one uint plane plus 1 shared signed int8 exponent byte per coeff packed 4/word:
// coeffs + ceil(coeffs/4) planes (19 vs 30 bf16 shared-v vs 45 bf16 default for SH3).
uint shRestMomentPlanes(uint rest_floats)
{
#if defined(SH_ADAM_FP8)
    uint coeffs = rest_floats / 3u;
    return coeffs + (coeffs + 3u) / 4u;
#elif defined(ADAM_MOMENTS_BF16) && defined(SH_ADAM_SHARED_V)
    return (rest_floats / 3u) * 2u;
#else
    return rest_floats * SH_MOMENT_WORDS;
#endif
}

float2 loadRestMoments(RWStructuredBuffer<uint> adam_rest, uint s, uint idx, uint max_splats)
{
#if defined(ADAM_MOMENTS_BF16)
    uint p = adam_rest[s * max_splats + idx];
    return float2(bf16Lo(p), bf16Hi(p));
#else
    return float2(asfloat(adam_rest[(s * 2u) * max_splats + idx]),
                  asfloat(adam_rest[(s * 2u + 1u) * max_splats + idx]));
#endif
}

void storeRestMoments(RWStructuredBuffer<uint> adam_rest, uint s, uint idx, uint max_splats,
                      float2 mv, inout uint rng)
{
#if defined(ADAM_MOMENTS_BF16)
    adam_rest[s * max_splats + idx] = packBf16(mv.x, mv.y, rng);
#else
    adam_rest[(s * 2u) * max_splats + idx] = asuint(mv.x);
    adam_rest[(s * 2u + 1u) * max_splats + idx] = asuint(mv.y);
#endif
}

#if defined(SH_ADAM_FP8) || defined(MAIN_ADAM_FP8)
static const float FP8_E4M3_MAX = 448.0;
static const float FP8_E4M3_MIN_SUB = 0.001953125;

float fp8Pow2(int e)
{
    return asfloat(uint((127 + e) << 23));
}

int fp8UnpackExp(uint exp_word, uint lane)
{
    uint shift = lane * 8u;
    int e = (int(exp_word << (24u - shift)) >> 24);
    return max(e, -126);
}

uint fp8PackExp(uint exp_word, uint lane, int e)
{
    uint shift = lane * 8u;
    uint mask = ~(0xFFu << shift);
    return (exp_word & mask) | (uint(e & 0xFF) << shift);
}

float fp8StochRoundNonNeg(float r_s, inout uint rng)
{
    if (r_s <= 0.0) return 0.0;
    int er = max(int(asuint(r_s) >> 23u) - 127, -6);
    float u = float(nextRoundingNoise(rng) >> 8u) * 5.9604644775390625e-8;
    return clamp(floor(r_s * fp8Pow2(3 - er) + u) * fp8Pow2(er - 3),
                 FP8_E4M3_MIN_SUB, FP8_E4M3_MAX);
}
#endif

#if defined(SH_ADAM_FP8)
void loadRestFp8Moments(RWStructuredBuffer<uint> adam_rest, uint k, uint idx, uint max_splats,
                        int exp_k, out float3 m, out float root_v, out uint prev_word)
{
    prev_word = adam_rest[k * max_splats + idx];
    float scale = fp8Pow2(exp_k);
    float4 v = float4(bit_cast<vector<FloatE4M3, 4>>(prev_word)) * scale;
    m = v.xyz;
    root_v = v.w;
}

int storeRestFp8Moments(RWStructuredBuffer<uint> adam_rest, uint k, uint idx, uint max_splats,
                        float3 m, float root_v, inout uint rng, uint prev_word)
{
    float amax = max(max(abs(m.x), abs(m.y)), max(abs(m.z), root_v));
    if (amax == 0.0)
    {
        if (prev_word != 0u)
            adam_rest[k * max_splats + idx] = 0u;
        return 0;
    }
    int e = clamp(int(asuint(amax) >> 23u) - 127 - 7, -126, 120);
    float inv_scale = fp8Pow2(-e);
    float4 scaled = float4(m * inv_scale, root_v * inv_scale);
    if (scaled.w > 0.0)
    {
        int er = max(int(asuint(scaled.w) >> 23u) - 127, -6);
        float u = float(nextRoundingNoise(rng) >> 8u) * 5.9604644775390625e-8;
        scaled.w = clamp(floor(scaled.w * fp8Pow2(3 - er) + u) * fp8Pow2(er - 3),
                         FP8_E4M3_MIN_SUB, FP8_E4M3_MAX);
    }
    uint word = bit_cast<uint>(vector<FloatE4M3, 4>(scaled));
    if (word != prev_word)
        adam_rest[k * max_splats + idx] = word;
    return e;
}
#endif

#if defined(ADAM_MOMENTS_BF16) && defined(SH_ADAM_SHARED_V)
void loadRestGroupMoments(RWStructuredBuffer<uint> adam_rest, uint k, uint idx, uint max_splats,
                          out float3 m, out float root_v, out uint prev0, out uint prev1)
{
    prev0 = adam_rest[(k * 2u) * max_splats + idx];
    prev1 = adam_rest[(k * 2u + 1u) * max_splats + idx];
    m = float3(bf16Lo(prev0), bf16Hi(prev0), bf16Lo(prev1));
    root_v = bf16Hi(prev1);
}

void storeRestGroupMoments(RWStructuredBuffer<uint> adam_rest, uint k, uint idx, uint max_splats,
                           float3 m, float root_v, inout uint rng, uint prev0, uint prev1)
{
    uint w0 = packBf16(m.x, m.y, rng);
    uint w1 = packBf16(m.z, root_v, rng);
    if (w0 != prev0)
        adam_rest[(k * 2u) * max_splats + idx] = w0;
    if (w1 != prev1)
        adam_rest[(k * 2u + 1u) * max_splats + idx] = w1;
}
#endif

#endif // TRAINER_ADAM_PRECISION_SLANG
