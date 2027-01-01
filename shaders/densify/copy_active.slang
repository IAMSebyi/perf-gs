// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Commits a shared-arena scatter without copying unused capacity (counts stay GPU-resident). AoS records
// are a contiguous prefix; SoA records occupy the live prefix of each capacity-strided component.

#include "common/execution.slang"

static const uint COPY_GROUP_SIZE = 256u;
static const uint COPY_ITEMS_PER_THREAD = 4u;
static const uint COPY_GROUP_ITEMS = COPY_GROUP_SIZE * COPY_ITEMS_PER_THREAD;

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareActiveCopyArgs(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    uniform uint record_words,
    uniform uint max_splats)
{
    uint words = min(count_buf[0], max_splats) * record_words;
    uint groups = 1u + (max(words, 1u) - 1u) / COPY_GROUP_SIZE;
    dispatch_args[0] = min(groups, LINEAR_DISPATCH_WIDTH);
    dispatch_args[1] = (groups + LINEAR_DISPATCH_WIDTH - 1u) / LINEAR_DISPATCH_WIDTH;
    dispatch_args[2] = 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareActiveCopyArgs4(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    uniform uint record_words,
    uniform uint max_splats)
{
    uint words = min(count_buf[0], max_splats) * record_words;
    uint groups = 1u + (max(words, 1u) - 1u) / COPY_GROUP_ITEMS;
    dispatch_args[0] = min(groups, LINEAR_DISPATCH_WIDTH);
    dispatch_args[1] = (groups + LINEAR_DISPATCH_WIDTH - 1u) / LINEAR_DISPATCH_WIDTH;
    dispatch_args[2] = 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareActiveCopyArgsSoA(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    uniform uint plane_count,
    uniform uint max_splats)
{
    uint count = min(count_buf[0], max_splats);
    uint groups_x = 1u + (max(count, 1u) - 1u) / COPY_GROUP_ITEMS;
    dispatch_args[0] = groups_x;
    dispatch_args[1] = plane_count;
    dispatch_args[2] = 1u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void copyActiveRecords(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<uint> source,
    RWStructuredBuffer<uint> destination,
    StructuredBuffer<uint> count_buf,
    uniform uint record_words,
    uniform uint destination_word_offset,
    uniform uint max_splats)
{
    uint total = min(count_buf[0], max_splats) * record_words;
    uint base = (gid.x + gid.y * LINEAR_DISPATCH_WIDTH) * COPY_GROUP_ITEMS + gtid.x;
    [unroll]
    for (uint k = 0u; k < COPY_ITEMS_PER_THREAD; ++k)
    {
        uint offset = base + k * COPY_GROUP_SIZE;
        if (offset < total)
            destination[destination_word_offset + offset] = source[offset];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void copyActiveRecordsSoA(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<uint> source,
    RWStructuredBuffer<uint> destination,
    StructuredBuffer<uint> count_buf,
    uniform uint destination_word_offset,
    uniform uint max_splats)
{
    uint count = min(count_buf[0], max_splats);
    uint plane_base = gid.y * max_splats;
    uint s_base = gid.x * COPY_GROUP_ITEMS + gtid.x;
    [unroll]
    for (uint k = 0u; k < COPY_ITEMS_PER_THREAD; ++k)
    {
        uint s = s_base + k * COPY_GROUP_SIZE;
        if (s < count)
        {
            uint offset = plane_base + s;
            destination[destination_word_offset + offset] = source[offset];
        }
    }
}