# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU Morton-order sort of the gaussian + adam-state buffers.

Verifies that after one ``pipeline.morton.reorder(world_min, world_max)``:

- Every input gaussian appears exactly once in the output (permutation,
  not lossy filter).
- The resulting sequence of Morton codes is monotonically non-decreasing.
- adam_state is permuted with the SAME permutation gaussians are
  (paired-move contract; if it drifts, the optimizer state desyncs).
- Tail slots [num_gaussians, max_splats) are left untouched (the render
  path never reads them).
"""

from __future__ import annotations

import numpy as np

from _pipeline_testkit import TestPipeline
from trainer.backend.densify.morton import morton_bounds


def _setup(gpu_device, max_splats: int = 64) -> TestPipeline:
    return TestPipeline(device=gpu_device, width=32, height=32, max_splats=max_splats)


def _spread21(v: int) -> int:
    """Python mirror of _spread21 in morton_sort.slang (for the oracle)."""
    x = v & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x <<  8)) & 0x100F00F00F00F00F
    x = (x | (x <<  4)) & 0x10C30C30C30C30C3
    x = (x | (x <<  2)) & 0x1249249249249249
    return x


def _morton63(x: int, y: int, z: int) -> int:
    return _spread21(x) | (_spread21(y) << 1) | (_spread21(z) << 2)


def _quantize(p: np.ndarray, world_min: np.ndarray,
              world_max: np.ndarray) -> np.ndarray:
    extent = np.maximum(world_max - world_min, 1e-6)
    t = np.clip((p - world_min) / extent, 0.0, 1.0)
    return (t * 2097151.0).astype(np.uint32)  # 2^21 - 1


def _cpu_morton(means: np.ndarray, world_min: np.ndarray,
                world_max: np.ndarray) -> np.ndarray:
    q = _quantize(means, world_min, world_max)
    return np.array([_morton63(int(qi[0]), int(qi[1]), int(qi[2])) for qi in q],
                    dtype=np.uint64)


def test_morton_sort_permutes_gaussians(gpu_device) -> None:
    max_splats = 64
    pipeline = _setup(gpu_device, max_splats=max_splats)

    # 32 gaussians deliberately scrambled in memory. Colors + opacities
    # made unique per index so we can identify each one after sorting.
    n = 32
    rng = np.random.default_rng(0)
    means = rng.uniform(-5.0, 5.0, size=(n, 3)).astype(np.float32)
    log_scales = np.log(np.full((n, 3), 0.05, dtype=np.float32))
    rot_quats = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1))
    opacities = np.linspace(0.1, 0.9, n).astype(np.float32)
    # Distinctive per-slot fingerprint in sh0 so we can verify pairing.
    color_logits = np.stack([np.arange(n, dtype=np.float32),
                             np.arange(n, dtype=np.float32) * 2.0,
                             np.arange(n, dtype=np.float32) * 3.0], axis=1)

    pipeline.set_primitive_from_numpy(
        means=means, log_scales=log_scales, rot_quats=rot_quats,
        opacities=opacities, color_logits=color_logits,
    )

    # Fingerprint adam_state per slot too, so a permute-mismatch shows up
    # as a paired-move violation. AdamState is 28 float32s = 112 bytes.
    adam_raw = np.zeros((max_splats, 28), dtype=np.float32)
    # Encode slot index in adam_state.mean_m.x for later cross-check.
    adam_raw[:, 0] = np.arange(max_splats, dtype=np.float32)
    pipeline.buffers.adam.state.copy_from_numpy(adam_raw)

    world_min = means.min(axis=0) - 1.0
    world_max = means.max(axis=0) + 1.0
    pipeline.morton.reorder(world_min, world_max)
    pipeline.device.wait_for_idle()

    # Read back post-sort state.
    raw = pipeline.buffers.primitive.values.to_numpy()
    floats = np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(-1, 14)
    sorted_means = floats[:n, 0:3]
    sorted_sh0 = floats[:n, 11:14]

    # (1) Permutation, not lossy: the multiset of means matches input.
    #     Sort both by lex(mean.xyz) and compare.
    def _lexsort(arr):
        return arr[np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))]
    assert np.allclose(_lexsort(sorted_means), _lexsort(means), atol=1e-5), \
        "morton_sort lost or duplicated a gaussian"

    # (2) Morton codes of the sorted means are monotonically non-decreasing.
    codes = _cpu_morton(sorted_means, world_min, world_max)
    assert np.all(codes[1:] >= codes[:-1]), \
        f"Morton codes not monotonic: first violation at {int(np.argmax(codes[1:] < codes[:-1]))}"

    # (3) adam_state permutation matches gaussians permutation. We stamped
    #     mean_m.x = slot_index; sh0.r = slot_index (color_logits[..., 0]).
    #     After sort, each output slot i must have mean_m.x == sh0.r.
    adam_out = pipeline.buffers.adam.state.to_numpy()
    adam_floats = np.frombuffer(adam_out.tobytes(), dtype=np.float32).reshape(-1, 28)
    sorted_mean_m_x = adam_floats[:n, 0]
    sorted_sh0_r = sorted_sh0[:, 0]
    assert np.allclose(sorted_mean_m_x, sorted_sh0_r), (
        "adam_state not moved in lockstep with gaussians: "
        f"first mismatch idx {int(np.argmax(sorted_mean_m_x != sorted_sh0_r))}")

    # (4) num_gaussians_counter is unchanged (permutation, not resize).
    counter = pipeline.buffers.primitive.active_count.to_numpy().view(np.uint32)[0]
    assert int(counter) == n, f"counter changed after Morton: {counter} != {n}"


def test_morton_sort_empty_scene_is_noop(gpu_device) -> None:
    """n=0 must not crash and must leave state alone."""
    pipeline = _setup(gpu_device, max_splats=32)
    world_min = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
    world_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    pipeline.morton.reorder(world_min, world_max)
    pipeline.device.wait_for_idle()
    counter = pipeline.buffers.primitive.active_count.to_numpy().view(np.uint32)[0]
    assert int(counter) == 0


def test_morton_bounds_pad_20pct() -> None:
    means = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    lo, hi = morton_bounds(means)
    # extent = 10 per axis; padded 20% -> [-2, 12].
    assert np.allclose(lo, [-2.0, -2.0, -2.0])
    assert np.allclose(hi, [12.0, 12.0, 12.0])


def test_morton_bounds_degenerate_axis() -> None:
    # All points share a coordinate on one axis -> extent floored to 1e-6.
    means = np.array([[0.0, 1.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    lo, hi = morton_bounds(means)
    assert hi[0] - lo[0] > 0.0  # never collapses to a zero-width box
    assert np.isclose(lo[1], 1.0 - 0.2 * 2.0)
    assert np.isclose(hi[1], 3.0 + 0.2 * 2.0)


def _spread10(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint32) & 0x3FF
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def _cpu_morton30(means: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    t = np.clip((means - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    q = (t * 1023.0).astype(np.uint32)
    return _spread10(q[:, 0]) | (_spread10(q[:, 1]) << 1) | (_spread10(q[:, 2]) << 2)


def test_morton_compact_fuses_mask_and_eta_carry(gpu_device) -> None:
    rng = np.random.default_rng(99)
    max_splats, pre_n, post_n = 70, 37, 45
    pipeline = _setup(gpu_device, max_splats=max_splats)
    means = rng.uniform(-5.0, 5.0, size=(post_n, 3)).astype(np.float32)
    sh0 = np.zeros((post_n, 3), dtype=np.float32)
    sh0[:, 0] = np.arange(post_n, dtype=np.float32)
    pipeline.set_primitive_from_numpy(
        means=means,
        log_scales=np.full((post_n, 3), -2.0, dtype=np.float32),
        rot_quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (post_n, 1)),
        opacities=np.zeros(post_n, dtype=np.float32),
        color_logits=sh0,
    )
    adam_data = np.zeros((max_splats, 28), dtype=np.float32)
    adam_data[:post_n, 0] = np.arange(post_n, dtype=np.float32)
    pipeline.buffers.adam.state.copy_from_numpy(adam_data.reshape(-1).view(np.uint8))

    # Mix KEEP (0), SPLIT (1), CLONE (2), PRUNE (3) before pre_n; tail children [pre_n:post_n] survive with cleared eta.
    actions = np.zeros(max_splats, dtype=np.uint32)
    actions[:pre_n] = rng.choice([0, 1, 2, 3], size=pre_n)
    valid = np.zeros(max_splats, dtype=np.uint32)
    valid[:post_n] = 1
    valid[:pre_n][actions[:pre_n] == 3] = 0
    eta_sig = np.zeros(max_splats, dtype=np.uint32)
    eta_sig[:post_n] = np.arange(1, post_n + 1, dtype=np.uint32) * 17

    b = pipeline.buffers
    b.densification.actions.copy_from_numpy(actions)
    b.densification.valid_mask.copy_from_numpy(valid)
    b.densification.pre_count.copy_from_numpy(np.array([pre_n], dtype=np.uint32))
    b.densification.post_count.copy_from_numpy(np.array([post_n], dtype=np.uint32))
    b.eta.n_total.copy_from_numpy(eta_sig)
    for comp in b.eta.components.values():
        comp.copy_from_numpy(eta_sig)

    lo, hi = morton_bounds(means)
    with pipeline.commands.recording("test_morton_compact"):
        pipeline.morton.record_masked(
            lo, hi, valid_mask=b.densification.valid_mask,
            post_count=b.densification.post_count, pre_count=b.densification.pre_count,
            action=b.densification.actions, carry_eta=True,
        )
    pipeline.device.wait_for_idle()

    kept = np.flatnonzero(valid[:post_n])
    live = len(kept)
    assert int(b.primitive.active_count.to_numpy().view(np.uint32)[0]) == live
    out = pipeline.primitives.read()
    sorted_ids = out["sh0"][:live, 0].astype(np.int64)
    np.testing.assert_array_equal(np.sort(sorted_ids), kept)
    codes = _cpu_morton30(out["mean"][:live], lo, hi)
    assert np.all(codes[1:] >= codes[:-1])
    adam_out = np.frombuffer(b.adam.state.to_numpy().tobytes(), dtype=np.float32).reshape(-1, 28)
    np.testing.assert_array_equal(adam_out[:live, 0].astype(np.int64), sorted_ids)
    carry_expected = np.where(
        (sorted_ids < pre_n) & ((actions[sorted_ids] == 0) | (actions[sorted_ids] == 2)),
        eta_sig[sorted_ids], 0,
    ).astype(np.uint32)
    np.testing.assert_array_equal(b.eta.n_total.to_numpy().view(np.uint32)[:live], carry_expected)
    for comp in b.eta.components.values():
        np.testing.assert_array_equal(comp.to_numpy().view(np.uint32)[:live], carry_expected)


def test_morton_compact_clamps_post_count_over_capacity(gpu_device) -> None:
    """When split_and_clone pushes active_count past max_splats, sort must not read stale tail keys."""
    rng = np.random.default_rng(7)
    max_splats = 64
    pipeline = _setup(gpu_device, max_splats=max_splats)
    means = rng.uniform(-2.0, 2.0, size=(max_splats, 3)).astype(np.float32)
    sh0 = np.zeros((max_splats, 3), dtype=np.float32)
    sh0[:, 0] = np.arange(max_splats, dtype=np.float32)
    pipeline.set_primitive_from_numpy(
        means=means,
        log_scales=np.full((max_splats, 3), -2.0, dtype=np.float32),
        rot_quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (max_splats, 1)),
        opacities=np.zeros(max_splats, dtype=np.float32),
        color_logits=sh0,
    )
    b = pipeline.buffers
    # Seed zero keys and out-of-range values past max_splats (stale bin_fused tail).
    stale_keys = np.zeros(pipeline.sort.resources.capacity, dtype=np.uint32)
    stale_vals = np.full(pipeline.sort.resources.capacity, 99999, dtype=np.uint32)
    pipeline.sort.resources.keys_lo.copy_from_numpy(stale_keys)
    pipeline.sort.resources.values.copy_from_numpy(stale_vals)
    valid = np.ones(max_splats, dtype=np.uint32)
    valid[:10] = 0
    b.densification.valid_mask.copy_from_numpy(valid)
    b.densification.post_count.copy_from_numpy(np.array([max_splats + 25], dtype=np.uint32))
    lo, hi = morton_bounds(means)
    with pipeline.commands.recording("test_morton_clamp"):
        pipeline.morton.record_masked(
            lo, hi, valid_mask=b.densification.valid_mask,
            post_count=b.densification.post_count,
        )
    pipeline.device.wait_for_idle()
    live = int(b.primitive.active_count.to_numpy().view(np.uint32)[0])
    assert live == max_splats - 10
    assert int(b.densification.post_count.to_numpy().view(np.uint32)[0]) == max_splats
    ids = pipeline.primitives.read()["sh0"][:live, 0].astype(np.int64)
    np.testing.assert_array_equal(np.sort(ids), np.arange(10, max_splats))
