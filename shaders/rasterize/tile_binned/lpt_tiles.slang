// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Descending 32-bin histogram LPT (longest-processing-time-first) tile schedule for
// forwardRasterizeFast. Pairs tiles with matching bucket counts inside 2-tile workgroups,
// launches heavy tiles first, and parks empty tiles together at the tail.

static const uint LPT_BINS = 32u;

[shader("compute")]
[numthreads(LPT_BINS, 1, 1)]
void clearTileHist32(
    uint3 gtid: SV_GroupThreadID,
    RWStructuredBuffer<uint> tile_hist)
{
    tile_hist[gtid.x] = 0u;
}

groupshared uint gs_lpt_hist[LPT_BINS];
groupshared uint gs_lpt_base[LPT_BINS];

uint lptBin(uint bucket_count)
{
    return (LPT_BINS - 1u) - min(LPT_BINS - 1u, bucket_count);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void tileHist32(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<uint> bucket_count,
    RWStructuredBuffer<uint> tile_hist,
    uniform uint num_tiles)
{
    uint tid = gtid.x;
    if (tid < LPT_BINS)
        gs_lpt_hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint t = dtid.x;
    if (t < num_tiles)
        InterlockedAdd(gs_lpt_hist[lptBin(bucket_count[t])], 1u);
    GroupMemoryBarrierWithGroupSync();

    if (tid < LPT_BINS)
    {
        uint cnt = gs_lpt_hist[tid];
        if (cnt != 0u)
            InterlockedAdd(tile_hist[tid], cnt);
    }
}

[shader("compute")]
[numthreads(LPT_BINS, 1, 1)]
void scanTileHist32(
    uint3 gtid: SV_GroupThreadID,
    RWStructuredBuffer<uint> tile_hist)
{
    uint lane = gtid.x;
    gs_lpt_hist[lane] = tile_hist[lane];
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        uint sum = 0u;
        [ForceUnroll]
        for (uint i = 0u; i < LPT_BINS; ++i)
        {
            uint v = gs_lpt_hist[i];
            gs_lpt_hist[i] = sum;
            sum += v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    tile_hist[lane] = gs_lpt_hist[lane];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scatterTileOrder32(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<uint> bucket_count,
    RWStructuredBuffer<uint> tile_hist,
    RWStructuredBuffer<uint> tile_order,
    uniform uint num_tiles)
{
    uint tid = gtid.x;
    if (tid < LPT_BINS)
        gs_lpt_hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint t = dtid.x;
    bool valid = t < num_tiles;
    uint bin = 0u;
    uint local_off = 0u;
    if (valid)
    {
        bin = lptBin(bucket_count[t]);
        InterlockedAdd(gs_lpt_hist[bin], 1u, local_off);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < LPT_BINS)
    {
        uint cnt = gs_lpt_hist[tid];
        if (cnt != 0u)
            InterlockedAdd(tile_hist[tid], cnt, gs_lpt_base[tid]);
    }
    GroupMemoryBarrierWithGroupSync();

    if (valid)
        tile_order[gs_lpt_base[bin] + local_off] = t;
}
