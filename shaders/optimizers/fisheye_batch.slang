// Accumulate separate view gradients without changing the standard Adam path.
#include "../common/types.slang"
#include "../common/half_pack.slang"
#include "../common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateFixed(uint3 id : SV_DispatchThreadID,
    RWStructuredBuffer<fixed_t> current, RWStructuredBuffer<fixed_t> sum,
    uniform uint count, uniform uint first)
{
    uint i = id.x;
    if (i >= count) return;
    sum[i] = (first != 0 ? fixed_t(0) : sum[i]) + current[i];
    current[i] = fixed_t(0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void restoreFixed(uint3 id : SV_DispatchThreadID,
    RWStructuredBuffer<fixed_t> current, StructuredBuffer<fixed_t> sum,
    uniform uint count)
{
    if (id.x < count) current[id.x] = sum[id.x];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateRest(uint3 id : SV_DispatchThreadID,
    RWStructuredBuffer<float2> current, RWStructuredBuffer<float2> sum,
    StructuredBuffer<uint> visible, StructuredBuffer<uint> num_gaussians_counter,
    uniform uint words_per_splat,
    uniform uint count, uniform uint first)
{
    uint i = id.x;
    if (i >= count) return;
    uint gid = i / words_per_splat;
    float2 value = float2(0.0);
    if (gid < num_gaussians_counter[0] && visible[gid / CLUSTER_SIZE] != 0u)
        value = current[i];
    sum[i] = (first != 0 ? float2(0.0) : sum[i]) + value;
    current[i] = float2(0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateVisibility(uint3 id : SV_DispatchThreadID,
    StructuredBuffer<uint> visible, RWStructuredBuffer<uint> combined,
    uniform uint count, uniform uint first)
{
    if (id.x < count) combined[id.x] = (first != 0 ? 0u : combined[id.x]) | visible[id.x];
}
