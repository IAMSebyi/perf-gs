// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Lightweight post-densify EMA tail averaging (InstantGS ema_decay style).
// Default mode averages (opacity, log_scale); optional mode averages all Gaussian3D fields.

#include "../common/types.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void emaUpdate(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<Gaussian3D> ema_buf,
    uniform float decay,
    uniform uint init_only,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid >= live) return;
    Gaussian3D g = gaussians[gid];
    if (init_only != 0u)
    {
        ema_buf[gid] = g;
        return;
    }
    Gaussian3D e = ema_buf[gid];
    float om = 1.0 - decay;
    e.mean = e.mean * decay + g.mean * om;
    e.log_scale = e.log_scale * decay + g.log_scale * om;
    float4 rq = e.rot_quat * decay + g.rot_quat * om;
    e.rot_quat = (dot(rq, rq) > 0.0) ? normalize(rq) : g.rot_quat;
    e.opacity = e.opacity * decay + g.opacity * om;
    e.sh0 = e.sh0 * decay + g.sh0 * om;
    ema_buf[gid] = e;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void emaCommit(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<Gaussian3D> ema_buf,
    uniform uint all_main,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (gid >= live) return;
    Gaussian3D g = gaussians[gid];
    Gaussian3D e = ema_buf[gid];
    if (all_main != 0u)
    {
        g = e;
    }
    else
    {
        g.opacity = e.opacity;
        g.log_scale = e.log_scale;
    }
    gaussians[gid] = g;
}
