// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Tensor-Core (CoopMat m16n8k16) fast back-to-front tile-binned backward rasterizer.
// Packs 8 splats per GEMM: rows [0..7] hold d_ln_a and rows [8..15] hold aT in gs_W.
// gs_B stores the 6 moment basis columns plus dlp_r and dlp_g in columns 6..7, so one
// [16, TILE_AREA] x [TILE_AREA, 8] GEMM produces both moments and R/G gradients.
// Blue uses a parallel 4-lane/splat dot against gs_db (128 B) overlapped with the GEMM,
// removing all RGB WaveActiveSum reductions from the inner splat loop.
// Uses 1 warp/wg (32 threads) for minimal LDS and zero cross-warp barrier tail-stall.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "checkpoint.slang"
#include "common/execution.slang"
#include "fast_common.slang"

using namespace linalg;

static const uint COOP_BATCH = 16u;
static const uint COOP_SPLATS = 8u;
static const uint B_DOT_ELEMS = TILE_AREA / 4u;  // 4 lanes/splat x 8 splats = 32 lanes
static const uint PAIRS_PER_LANE = TILE_AREA / (RASTER_BUCKET_SIZE * 2u);  // 1 on 8x8, 2 on 16x8
static const uint ROWS_PER_LANE = PAIRS_PER_LANE * 2u;

struct CoopFastSlot
{
    float2 mean;
    float3 conic_log2;
    float  log2_amp;
    uint   gid;
    uint   rg;
    uint   b_pad;
};

groupshared CoopFastSlot gs_slots[RASTER_BUCKET_SIZE];
groupshared half gs_W[COOP_BATCH * TILE_AREA];
groupshared half gs_B[TILE_AREA * 8u];
groupshared float gs_M[COOP_BATCH * 8u];
groupshared half gs_db[TILE_AREA];

void _backwardCoopImpl<let TRACK_SG : bool, let TRACK_BW : bool>(
    uint3 gid,
    uint3 gtid,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> live_buckets,
    StructuredBuffer<uint> live_bucket_total,
    StructuredBuffer<uint2> raster_checkpoints,
    StructuredBuffer<CameraData> camera,
    RWTexture2D<float4> output_image,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> dL_dC_texture,
    RWStructuredBuffer<float> seed_aos,
    uint track_blend_weight,
    float blend_weight_scale,
    uint track_screen_grad,
    uint views)
{
    uint lane = WaveGetLaneIndex() % RASTER_BUCKET_SIZE;
    uint live_total = live_bucket_total[0];
    uint slot_id = gid.x + gid.y * LINEAR_DISPATCH_WIDTH;
    if (slot_id >= live_total) return;

    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 grid_tiles = (frame_dim_px + uint2(TILE_WIDTH, TILE_HEIGHT) - 1u)
                       / uint2(TILE_WIDTH, TILE_HEIGHT);

    uint2 lb = live_buckets[slot_id];
    uint tile_idx = lb.x;
    uint view = tile_idx / (grid_tiles.x * grid_tiles.y);
    uint local_bucket = lb.y;
    uint tile_origin_x = (tile_idx % grid_tiles.x) * TILE_WIDTH;
    uint tile_origin_y = ((tile_idx / grid_tiles.x) % grid_tiles.y) * TILE_HEIGHT;
    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    uint cp_bucket = bucket_offsets[tile_idx] + local_bucket;
    uint bucket_begin = local_bucket * RASTER_BUCKET_SIZE;
    uint bucket_end = min(bucket_begin + RASTER_BUCKET_SIZE, tile_count);
    uint bucket_count = (bucket_end > bucket_begin) ? (bucket_end - bucket_begin) : 0u;
    if (bucket_count == 0u) return;

    if (lane < bucket_count)
    {
        uint g_idx = sorted_gaussian_ids[t_start + bucket_end - 1u - lane];
        BlendData bd = blend_data[g_idx];
        CoopFastSlot fs;
        fs.mean = bd.mean;
        fs.conic_log2 = bd.conic * NEG_HALF_LOG2E;
        float amp = bd.amplitude;
        fs.log2_amp = (amp > 0.0) ? log2(amp) : -100.0;
        fs.gid = g_idx;

#ifdef COMPACT_BLEND
        fs.rg = bd.rg;
        fs.b_pad = bd.b_pad;
#else
        fs.rg = packHalf2(bd.color.x, bd.color.y);
        fs.b_pad = packHalf2(bd.color.z, 0.0);
#endif
        gs_slots[lane] = fs;
    }
    GroupMemoryBarrierWithGroupSync();

    uint col = lane % TILE_WIDTH;
    uint row_group = lane / TILE_WIDTH;
    uint row_base = row_group * ROWS_PER_LANE;
    uint px_x = tile_origin_x + col;
    uint py_base = tile_origin_y + row_base;

    float2 T_post[PAIRS_PER_LANE];
    half2 rec[PAIRS_PER_LANE];
    half2 dlp_r[PAIRS_PER_LANE];
    half2 dlp_g[PAIRS_PER_LANE];
    half2 dlp_b[PAIRS_PER_LANE];
    uint2 live_end[PAIRS_PER_LANE];
    uint lane_max_live = 0u;

    [unroll]
    for (uint p = 0u; p < PAIRS_PER_LANE; ++p)
    {
        float2 T_init = float2(0.0);
        float2 rec_init = float2(0.0);
        float2 dr = float2(0.0), dg = float2(0.0), db = float2(0.0);
        uint2 le = uint2(0u);
        [unroll]
        for (uint m = 0u; m < 2u; ++m)
        {
            uint lr = row_base + p * 2u + m;
            uint py = tile_origin_y + lr;
            if (px_x < frame_dim_px.x && py < frame_dim_px.y)
            {
                uint2 px = uint2(px_x, py);
                uint2 src = atlasPixel(px, view, views, frame_dim_px.y);
                uint proc = gaussian_count_per_pixel[src];
                if (proc > bucket_begin)
                {
                    uint end_rel = min(proc - bucket_begin, bucket_count);
                    le[m] = end_rel;
                    lane_max_live = max(lane_max_live, end_rel);
                    float gain = camera[view].lensGain(px);
                    float4 dl = dL_dC_texture[src];
                    float3 dlr = dl.rgb * gain;
                    float4 out_px = output_image[src];
                    float T_final = 1.0 - out_px.a;
                    dr[m] = dlr.x * GRAD_HALF_SCALE;
                    dg[m] = dlr.y * GRAD_HALF_SCALE;
                    db[m] = dlr.z * GRAD_HALF_SCALE;
                    if (proc > bucket_end)
                    {
                        float T_end;
                        float3 C_end;
                        unpackCheckpoint(
                            raster_checkpoints[checkpointIndex(cp_bucket + 1u, lr * TILE_WIDTH + col)],
                            T_end, C_end);
                        float3 C_behind = (out_px.rgb / gain) - C_end;
                        T_init[m] = T_end * T_HALF_SCALE;
                        rec_init[m] = ((dot(dlr, C_behind) - dl.a * T_final) / max(T_end, 1e-6)) * GRAD_HALF_SCALE;
                    }
                    else
                    {
                        T_init[m] = T_final * T_HALF_SCALE;
                        rec_init[m] = (-dl.a) * GRAD_HALF_SCALE;
                    }
                }
            }
        }
        T_post[p] = T_init;
        rec[p] = half2(rec_init);
        dlp_r[p] = half2(dr);
        dlp_g[p] = half2(dg);
        dlp_b[p] = half2(db);
        live_end[p] = le;
    }

    uint max_live = WaveActiveMax(lane_max_live);
    if (max_live == 0u) return;

    float px_xf = float(px_x) + 0.5;
    float py0_f = float(py_base) + 0.5;
    float fcol = float(col);
    float fcol2 = fcol * fcol;
    float tile_ox = float(tile_origin_x) + 0.5;
    float tile_oy = float(tile_origin_y) + 0.5;

    [unroll]
    for (uint p = 0u; p < PAIRS_PER_LANE; ++p)
    {
        [unroll]
        for (uint m = 0u; m < 2u; ++m)
        {
            uint lr = row_base + p * 2u + m;
            uint pid = lr * TILE_WIDTH + col;
            float fr = float(lr);
            gs_B[pid * 8u + 0u] = half(1.0);
            gs_B[pid * 8u + 1u] = half(fcol);
            gs_B[pid * 8u + 2u] = half(fcol2);
            gs_B[pid * 8u + 3u] = half(fr);
            gs_B[pid * 8u + 4u] = half(fcol * fr);
            gs_B[pid * 8u + 5u] = half(fr * fr);
            gs_B[pid * 8u + 6u] = (m == 0u) ? dlp_r[p].x : dlp_r[p].y;
            gs_B[pid * 8u + 7u] = (m == 0u) ? dlp_g[p].x : dlp_g[p].y;
            gs_db[pid] = (m == 0u) ? dlp_b[p].x : dlp_b[p].y;
        }
    }

    const half2 h_t_scale = half2(half(T_HALF_SCALE));

    uint s = bucket_count - max_live;
    while (s < bucket_count)
    {
        uint n_act = 0u;
        uint my_slot = 0u;
        float3 my_rgb = float3(0.0);
        float3 my_aux = float3(0.0);
        while (s < bucket_count && n_act < COOP_SPLATS)
        {
            uint s_rev = bucket_count - 1u - s;
            CoopFastSlot fs = gs_slots[s];
            ++s;

            float dx = fs.mean.x - px_xf;
            float dy0 = fs.mean.y - py0_f;
            float H = fs.conic_log2.x * dx;
            float K = fs.conic_log2.y * dx;
            float Y = fs.conic_log2.z * dy0 + K;
            float power_cur = fma(dx, H, fma(dy0, Y + K, fs.log2_amp));
            float diff_cur = fma(-2.0, Y, fs.conic_log2.z);
            float two_c = 2.0 * fs.conic_log2.z;

            float pow_p[PAIRS_PER_LANE * 2u];
            bool any_hit = false;
            [unroll]
            for (uint r = 0u; r < PAIRS_PER_LANE * 2u; ++r)
            {
                pow_p[r] = power_cur;
                uint le = ((r & 1u) == 0u) ? live_end[r >> 1u].x : live_end[r >> 1u].y;
                if (s_rev < le && power_cur >= MIN_ALPHA_LOG2)
                    any_hit = true;
                power_cur += diff_cur;
                diff_cur += two_c;
            }
            if (!WaveActiveAnyTrue(any_hit))
                continue;

            float2 rg = unpackHalf2(fs.rg);
            float2 bp = unpackHalf2(fs.b_pad);
            half hr = half(rg.x), hg = half(rg.y), hb = half(bp.x);
            float3 conic = (TRACK_SG && track_screen_grad != 0u)
                ? (fs.conic_log2 * NEG_TWO_LN2) : float3(0.0);
            float dx_b = (TRACK_SG && track_screen_grad != 0u) ? (fs.mean.x - tile_ox) : 0.0;
            float dy_b = (TRACK_SG && track_screen_grad != 0u) ? (fs.mean.y - tile_oy) : 0.0;
            float dpx = fcol - dx_b;

            float ax_lane = 0.0, ay_lane = 0.0, bw_lane = 0.0;
            uint wbase = n_act * TILE_AREA;

            [unroll]
            for (uint p = 0u; p < PAIRS_PER_LANE; ++p)
            {
                float p0 = pow_p[p * 2u];
                float p1 = pow_p[p * 2u + 1u];
                bool v0 = (s_rev < live_end[p].x) && (p0 >= MIN_ALPHA_LOG2);
                bool v1 = (s_rev < live_end[p].y) && (p1 >= MIN_ALPHA_LOG2);
                bool unc0 = v0 && (p0 <= MAX_ALPHA_LOG2);
                bool unc1 = v1 && (p1 <= MAX_ALPHA_LOG2);
                float a0 = v0 ? (unc0 ? exp2(min(p0, 0.0)) : ALPHA_MAX) : 0.0;
                float a1 = v1 ? (unc1 ? exp2(min(p1, 0.0)) : ALPHA_MAX) : 0.0;
                float2 af = float2(a0, a1);
                float2 Tp_f = min(float2(T_HALF_SCALE), T_post[p] / (float2(1.0) - af));
                T_post[p] = Tp_f;
                half2 alpha = half2(af);
                half2 aT = half2(af * Tp_f);
                half2 delta = (hr * dlp_r[p] + hg * dlp_g[p] + hb * dlp_b[p]) - rec[p];
                rec[p] = alpha * delta + rec[p];
                half2 d_ln_a = aT * delta;

                uint lr0 = row_base + p * 2u;
                uint pid0 = lr0 * TILE_WIDTH + col;
                float w0 = unc0 ? float(d_ln_a.x) : 0.0;
                float w1 = unc1 ? float(d_ln_a.y) : 0.0;
                gs_W[wbase + pid0] = unc0 ? d_ln_a.x : half(0.0);
                gs_W[wbase + pid0 + TILE_WIDTH] = unc1 ? d_ln_a.y : half(0.0);
                uint abase = (n_act + COOP_SPLATS) * TILE_AREA;
                gs_W[abase + pid0] = aT.x;
                gs_W[abase + pid0 + TILE_WIDTH] = aT.y;

                if (TRACK_SG && track_screen_grad != 0u)
                {
                    float dpy0 = float(lr0) - dy_b;
                    float dpy1 = dpy0 + 1.0;
                    ax_lane += abs(w0) * abs(conic.x * dpx + conic.y * dpy0)
                             + abs(w1) * abs(conic.x * dpx + conic.y * dpy1);
                    ay_lane += abs(w0) * abs(conic.y * dpx + conic.z * dpy0)
                             + abs(w1) * abs(conic.y * dpx + conic.z * dpy1);
                }
                if (TRACK_BW && track_blend_weight != 0u)
                    bw_lane += float(aT.x + aT.y);
            }

            float sax = (TRACK_SG && track_screen_grad != 0u) ? WaveActiveSum(ax_lane) : 0.0;
            float say = (TRACK_SG && track_screen_grad != 0u) ? WaveActiveSum(ay_lane) : 0.0;
            float sbw = (TRACK_BW && track_blend_weight != 0u) ? WaveActiveSum(bw_lane) : 0.0;
            if (lane == n_act)
            {
                my_slot = s - 1u;
                if (TRACK_SG || TRACK_BW)
                    my_aux = float3(sax, say, sbw);
            }
            ++n_act;
        }
        if (n_act == 0u) break;

        GroupMemoryBarrierWithGroupSync();
        CoopMat<float, MemoryScope.Subgroup, 16, 8, CoopMatMatrixUse.MatrixAccumulator> acc;
        acc.fill(0.0);
        [unroll]
        for (uint k = 0u; k < TILE_AREA; k += 16u)
        {
            let matW = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>.Load<CoopMatMatrixLayout.RowMajor>(gs_W, k, TILE_AREA);
            let matB = CoopMat<half, MemoryScope.Subgroup, 16, 8, CoopMatMatrixUse.MatrixB>.Load<CoopMatMatrixLayout.RowMajor>(gs_B, k * 8u, 8u);
            acc = coopMatMulAdd<float, false>(matW, matB, acc);
        }
        uint sb_id = lane >> 2u;
        uint sq_id = lane & 3u;
        float cb_part = 0.0;
        if (sb_id < n_act)
        {
            uint rbase = (sb_id + COOP_SPLATS) * TILE_AREA + sq_id * B_DOT_ELEMS;
            uint dbase = sq_id * B_DOT_ELEMS;
            [unroll]
            for (uint j = 0u; j < B_DOT_ELEMS; ++j)
                cb_part += float(gs_W[rbase + j] * gs_db[dbase + j]);
        }
        uint b_base = (min(lane, COOP_SPLATS - 1u)) << 2u;
        float cb0 = WaveReadLaneAt(cb_part, b_base + 0u);
        float cb1 = WaveReadLaneAt(cb_part, b_base + 1u);
        float cb2 = WaveReadLaneAt(cb_part, b_base + 2u);
        float cb3 = WaveReadLaneAt(cb_part, b_base + 3u);
        acc.Store<CoopMatMatrixLayout.RowMajor>(gs_M, 0u, 8u);
        GroupMemoryBarrierWithGroupSync();

        if (lane < n_act)
        {
            CoopFastSlot fs = gs_slots[my_slot];
            float3 conic = fs.conic_log2 * NEG_TWO_LN2;
            float dx_b = fs.mean.x - tile_ox;
            float dy_b = fs.mean.y - tile_oy;
            float inv_amp = (fs.log2_amp > -99.0) ? exp2(-fs.log2_amp) : 0.0;
            uint mo = lane * 8u;
            float m00 = gs_M[mo + 0u], m10 = gs_M[mo + 1u], m20 = gs_M[mo + 2u];
            float m01 = gs_M[mo + 3u], m11 = gs_M[mo + 4u], m02 = gs_M[mo + 5u];
            uint co = (lane + COOP_SPLATS) * 8u;
            my_rgb = float3(gs_M[co + 6u], gs_M[co + 7u], (cb0 + cb1) + (cb2 + cb3));
            float s_dx = m10 - dx_b * m00;
            float s_dy = m01 - dy_b * m00;
            uint base = fs.gid * SEED_AOS_STRIDE;

            float g0 = (conic.x * s_dx + conic.y * s_dy) * GRAD_UNSCALE;
            float g1 = (conic.y * s_dx + conic.z * s_dy) * GRAD_UNSCALE;
            float g2 = (-0.5 * ((dx_b * dx_b) * m00 - 2.0 * dx_b * m10 + m20)) * GRAD_UNSCALE;
            float g3 = (-((dx_b * dy_b) * m00 - dx_b * m01 - dy_b * m10 + m11)) * GRAD_UNSCALE;
            float g4 = (-0.5 * ((dy_b * dy_b) * m00 - 2.0 * dy_b * m01 + m02)) * GRAD_UNSCALE;
            float g5 = (m00 * inv_amp) * GRAD_UNSCALE;
            float g6 = my_rgb.x * (SH_C0 * GRAD_UNSCALE);
            float g7 = my_rgb.y * (SH_C0 * GRAD_UNSCALE);
            float g8 = my_rgb.z * (SH_C0 * GRAD_UNSCALE);

            if (g0 != 0.0) InterlockedAdd(seed_aos[base + 0u], g0);
            if (g1 != 0.0) InterlockedAdd(seed_aos[base + 1u], g1);
            if (g2 != 0.0) InterlockedAdd(seed_aos[base + 2u], g2);
            if (g3 != 0.0) InterlockedAdd(seed_aos[base + 3u], g3);
            if (g4 != 0.0) InterlockedAdd(seed_aos[base + 4u], g4);
            if (g5 != 0.0) InterlockedAdd(seed_aos[base + 5u], g5);
            if (g6 != 0.0) InterlockedAdd(seed_aos[base + 6u], g6);
            if (g7 != 0.0) InterlockedAdd(seed_aos[base + 7u], g7);
            if (g8 != 0.0) InterlockedAdd(seed_aos[base + 8u], g8);
            if (TRACK_SG && track_screen_grad != 0u)
            {
                float g9 = my_aux.x * GRAD_UNSCALE;
                float g10 = my_aux.y * GRAD_UNSCALE;
                if (g9 != 0.0) InterlockedAdd(seed_aos[base + 9u], g9);
                if (g10 != 0.0) InterlockedAdd(seed_aos[base + 10u], g10);
            }
            if (TRACK_BW && track_blend_weight != 0u)
            {
                float g11 = my_aux.z * (BW_UNSCALE * blend_weight_scale);
                if (g11 != 0.0) InterlockedAdd(seed_aos[base + 11u], g11);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

#define DEFINE_COOP_BWD_ENTRY(NAME, TSG, TBW)                                           \
[shader("compute")]                                                                     \
[numthreads(RASTER_BUCKET_SIZE, 1, 1)]                                                 \
void NAME(                                                                              \
    uint3 gid: SV_GroupID,                                                              \
    uint3 gtid: SV_GroupThreadID,                                                       \
    StructuredBuffer<BlendData> blend_data,                                             \
    StructuredBuffer<uint> tile_start,                                                  \
    StructuredBuffer<uint> tile_end,                                                    \
    StructuredBuffer<uint> sorted_gaussian_ids,                                         \
    StructuredBuffer<uint> bucket_offsets,                                              \
    StructuredBuffer<uint2> live_buckets,                                               \
    StructuredBuffer<uint> live_bucket_total,                                           \
    StructuredBuffer<uint2> raster_checkpoints,                                         \
    StructuredBuffer<CameraData> camera,                                                \
    RWTexture2D<float4> output_image,                                                   \
    RWTexture2D<uint> gaussian_count_per_pixel,                                         \
    RWTexture2D<float4> dL_dC_texture,                                                  \
    RWStructuredBuffer<float> seed_aos,                                                 \
    uniform uint track_blend_weight,                                                    \
    uniform float blend_weight_scale,                                                   \
    uniform uint track_screen_grad,                                                     \
    uniform uint views)                                                                 \
{                                                                                       \
    _backwardCoopImpl<TSG, TBW>(                                                        \
        gid, gtid, blend_data, tile_start, tile_end, sorted_gaussian_ids,               \
        bucket_offsets, live_buckets, live_bucket_total, raster_checkpoints,            \
        camera, output_image, gaussian_count_per_pixel, dL_dC_texture, seed_aos,        \
        track_blend_weight, blend_weight_scale, track_screen_grad, views);              \
}

DEFINE_COOP_BWD_ENTRY(backwardCoopFast,        true,  true)
DEFINE_COOP_BWD_ENTRY(backwardCoopFastSG,      true,  false)
DEFINE_COOP_BWD_ENTRY(backwardCoopFastNoTrack, false, false)
