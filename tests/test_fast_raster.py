# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Parity tests for the fast back-to-front forward/backward rasterizers (Step 3)."""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.render.pipeline import TrainingPipeline, batch_capacity
from trainer.config.config import (
    AdamLRs,
    AppearanceConfig,
    OptimizerConfig,
    DensificationProperties,
    IterationContextualVariables,
    LossConfig,
    RasterConfig,
    StructureConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _scene_and_camera(width: int, height: int, count: int):
    rng = np.random.default_rng(7)
    means = np.column_stack([
        rng.uniform(-1.5, 1.5, count),
        rng.uniform(-1.0, 1.0, count),
        rng.uniform(2.0, 6.0, count),
    ]).astype(np.float32)
    log_scales = np.log(rng.uniform(0.08, 0.35, (count, 3))).astype(np.float32)
    quats = rng.normal(size=(count, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = rng.uniform(0.1, 0.995, count).astype(np.float32)
    color_logits = rng.uniform(-0.8, 0.8, (count, 3)).astype(np.float32)
    target = np.clip(rng.uniform(0.0, 1.0, (height, width, 4)), 0.0, 1.0).astype(np.float32)
    target[..., 3] = 1.0

    view = np.eye(4, dtype=np.float32)
    focal = 0.5 * width / np.tan(0.5 * np.deg2rad(60.0))
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 2.0 * focal / width
    proj[1, 1] = 2.0 * focal / height
    proj[2, 2] = 100.0 / (100.0 - 0.01)
    proj[2, 3] = -100.0 * 0.01 / (100.0 - 0.01)
    proj[3, 2] = 1.0
    cam = Camera(view_matrix=view, proj_matrix=proj, image_size=(width, height))
    return (means, log_scales, quats, opacities, color_logits), target, cam


def test_fast_forward_and_backward_match_reference_odd_dims() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(
        hardness_value=1.0,
        sh_degree=0,
        densification_variables=DensificationProperties(
            track_blend_weight=True,
            track_screen_grad=True,
        ),
    )

    outputs = {}
    fmt = fixed_point_format(dev)
    for fast in (False, True):
        pipeline = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(mip_enabled=False, fast_backward=fast, cluster_cull=False),
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
            appearance_config=AppearanceConfig(sh_degree=0),
            densify_mode=DensificationMode.NONE,
        )
        pipeline.set_gaussians(*params)
        packed = pipeline.targets.pack(target)
        pipeline.targets.upload(packed)
        pipeline.targets.select(packed)
        pipeline.optimizer.zero_grad()
        pipeline.densify_stats.clear()
        with pipeline.commands.recording("parity"):
            pipeline.record_forward(cam, ctx)
            pipeline.record_loss(ctx)
            pipeline.backward.record(ctx, pipeline._stbn_kwargs(ctx))
        pipeline.runtime.wait_for_idle()
        grads = {
            k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            for k, buf in pipeline.buffers.gradients.params.items()
        }
        grads["screen_x"] = (
            pipeline.buffers.gradients.screen_x.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        grads["screen_y"] = (
            pipeline.buffers.gradients.screen_y.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        grads["blend_w"] = (
            pipeline.buffers.densification.blend_weight.to_numpy().view(fmt.dtype)[:count].astype(np.float64)
            / fmt.scale
        )
        outputs[fast] = (
            pipeline.read_output_image(),
            pipeline.buffers.raster.gaussian_count_per_pixel.to_numpy()[:height, :width],
            grads,
        )

    img_ref, cnt_ref, grad_ref = outputs[False]
    img_fast, cnt_fast, grad_fast = outputs[True]
    # half2 exp2 in forward_fast adds ~5e-4 max error (~0.13 of an 8-bit code value).
    assert np.abs(img_ref - img_fast).max() < 1e-3, f"max_abs={np.abs(img_ref - img_fast).max()}"
    assert np.array_equal(cnt_ref, cnt_fast)
    for name, ref in grad_ref.items():
        got = grad_fast[name]
        rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
        cos = float(np.dot(ref, got) / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-12))
        assert cos > 0.9999, f"{name}: cos={cos}"
        assert rel_l2 < 1e-2, f"{name}: rel_l2={rel_l2}"


def test_fast_backward_specialized_variants_match_reference() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    fmt = fixed_point_format(dev)
    for track_sg in (True, False):
        ctx = IterationContextualVariables(
            hardness_value=1.0,
            sh_degree=0,
            densification_variables=DensificationProperties(
                track_blend_weight=False,
                track_screen_grad=track_sg,
            ),
        )
        outs = {}
        for fast in (False, True):
            pipeline = TrainingPipeline(
                dev, width, height, max_splats=64, max_sort_pairs=4096,
                raster_config=RasterConfig(mip_enabled=False, fast_backward=fast, cluster_cull=False),
                loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
                appearance_config=AppearanceConfig(sh_degree=0),
                densify_mode=DensificationMode.NONE,
            )
            pipeline.set_gaussians(*params)
            packed = pipeline.targets.pack(target)
            pipeline.targets.upload(packed)
            pipeline.targets.select(packed)
            pipeline.optimizer.zero_grad()
            pipeline.densify_stats.clear()
            with pipeline.commands.recording("parity_spec"):
                pipeline.record_forward(cam, ctx)
                pipeline.record_loss(ctx)
                pipeline.backward.record(ctx, pipeline._stbn_kwargs(ctx))
            pipeline.runtime.wait_for_idle()
            outs[fast] = {
                k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                for k, buf in pipeline.buffers.gradients.params.items()
            }
        for name, ref in outs[False].items():
            got = outs[True][name]
            rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
            cos = float(np.dot(ref, got) / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-12))
            assert cos > 0.9999, f"sg={track_sg} {name}: cos={cos}"
            assert rel_l2 < 1e-2, f"sg={track_sg} {name}: rel_l2={rel_l2}"


def test_fused_binning_and_fused_backward_adam_match_reference() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(
        hardness_value=1.0,
        sh_degree=0,
        densification_variables=DensificationProperties(
            track_blend_weight=False,
            track_screen_grad=True,
        ),
    )
    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2e-2, color=2.5e-3, sh_rest=1e-4)

    def run_steps(fast: bool, fused_adam: bool, fused_bin: bool, sparse_adam: bool):
        p = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(
                mip_enabled=False, fast_backward=fast,
                fused_backward_adam=fused_adam, fused_binning=fused_bin,
                fused_binning_depth_bits=12, cluster_cull=False,
            ),
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
            appearance_config=AppearanceConfig(sh_degree=0),
            optimizer_config=OptimizerConfig(sparse_adam=sparse_adam),
            densify_mode=DensificationMode.NONE,
        )
        p.set_gaussians(*params)
        packed = p.targets.pack(target)
        p.targets.upload(packed)
        p.targets.select(packed)
        p.train_step(cam, lrs=lrs, contextual=ctx)
        p.runtime.wait_for_idle()
        img = p.read_output_image().copy()
        g = p.buffers.primitive.values.to_numpy().view(np.float32).reshape(64, -1)[:count].copy()
        return img, g

    img_ref, g_ref = run_steps(False, False, False, False)
    img_fused, g_fused = run_steps(True, True, True, False)
    img_sparse, g_sparse = run_steps(True, True, True, True)

    assert np.abs(img_ref - img_fused).max() < 2e-3, f"img max_abs={np.abs(img_ref - img_fused).max()}"
    assert np.all(np.isfinite(g_fused))
    assert np.all(np.isfinite(g_sparse))
    # First Adam step with zero initial moments: updated splats match closely.
    rel = np.linalg.norm(g_ref - g_fused) / max(np.linalg.norm(g_ref), 1e-8)
    assert rel < 1e-3, f"fused step rel_l2={rel}"
    rel_s = np.linalg.norm(g_fused - g_sparse) / max(np.linalg.norm(g_fused), 1e-8)
    assert rel_s < 1e-3, f"sparse step rel_l2={rel_s}"


def test_coopmat_backward_matches_reference() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float)
            and dev.has_feature(spy.Feature.half)
            and dev.has_feature(spy.Feature.cooperative_matrix)):
        return
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    fmt = fixed_point_format(dev)
    for track_sg, track_bw in ((True, True), (True, False), (False, False)):
        ctx = IterationContextualVariables(
            hardness_value=1.0,
            sh_degree=0,
            densification_variables=DensificationProperties(
                track_blend_weight=track_bw,
                track_screen_grad=track_sg,
            ),
        )
        outs = {}
        for coop in (False, True):
            p = TrainingPipeline(
                dev, width, height, max_splats=64, max_sort_pairs=4096,
                raster_config=RasterConfig(
                    mip_enabled=False, fast_backward=True,
                    coopmat_backward=coop, cluster_cull=False,
                ),
                loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
                appearance_config=AppearanceConfig(sh_degree=0),
                densify_mode=DensificationMode.NONE,
            )
            p.set_gaussians(*params)
            packed = p.targets.pack(target)
            p.targets.upload(packed)
            p.targets.select(packed)
            p.optimizer.zero_grad()
            p.densify_stats.clear()
            with p.commands.recording("parity_coop"):
                p.record_forward(cam, ctx)
                p.record_loss(ctx)
                p.backward.record(ctx, p._stbn_kwargs(ctx))
            p.runtime.wait_for_idle()
            d = {
                k: buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                for k, buf in p.buffers.gradients.params.items()
            }
            if track_sg:
                d["sx"] = p.buffers.gradients.screen_x.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                d["sy"] = p.buffers.gradients.screen_y.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            if track_bw:
                d["bw"] = p.buffers.densification.blend_weight.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
            outs[coop] = d
        for name, ref in outs[False].items():
            got = outs[True][name]
            rel_l2 = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-8)
            assert rel_l2 < 1e-4, f"sg={track_sg} bw={track_bw} {name}: rel_l2={rel_l2}"


def _errors(name, ref, got):
    assert np.isfinite(got).all(), name
    diff = got - ref
    maximum = np.max(np.abs(diff))
    relative = np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-8)
    print(f"{name} max={maximum:.6g} rel={relative:.6g}")
    return maximum, relative


def test_compact_and_half2_raster_parity(gpu_device):
    dev = gpu_device
    if not all(dev.has_feature(f) for f in (spy.Feature.half, spy.Feature.atomic_float,
                                          spy.Feature.cooperative_matrix)):
        pytest.skip("Requires fast backward and cooperative matrices")
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(hardness_value=1.0, sh_degree=0)
    fmt = fixed_point_format(dev)

    def render(compact, coop=True, half2=False):
        p = TrainingPipeline(
            dev, width, height, max_splats=64, max_sort_pairs=4096,
            raster_config=RasterConfig(fast_backward=True, coopmat_backward=coop, cluster_cull=False,
                                       compact_blend=compact, half2_fwd_ssim=half2),
            loss_config=LossConfig(ssim_window=3), densify_mode=DensificationMode.NONE)
        assert p.buffers.raster.blend_data.storage.size == 64 * (32 if compact else 40)
        assert p.loss.image_gradient.format == (spy.Format.rgba16_float if half2 else spy.Format.rgba32_float)
        p.set_gaussians(*params)
        p.targets.select(p.targets.create(target))
        p.optimizer.zero_grad()
        p.densify_stats.clear()
        with p.commands.recording("compact_parity"):
            p.record_forward(cam, ctx)
            p.record_loss(ctx)
            p.record_backward(ctx)
        p.runtime.wait_for_idle()
        grad = np.stack([buf.to_numpy().view(fmt.dtype)[:count].astype(np.float64) / fmt.scale
                         for buf in p.buffers.gradients.params.values()])
        return p.read_output_image(), p.loss.image_gradient.to_numpy().astype(np.float32), grad

    reference = render(False)
    for compact, coop in [(True, True), (True, False)]:
        result = render(compact, coop)
        for name, ref, got in zip(("image", "dL_dC", "parameters"), reference, result):
            maximum, relative = _errors(f"compact={compact} coop={coop} {name}", ref, got)
            if name == "parameters":
                # Independent FP32 atomic summation order between launches.
                assert relative < (1e-6 if coop else 0.01)
            else:
                assert maximum == 0 if coop else relative < 0.01

    for name, ref, got in zip(("image", "dL_dC", "parameters"), reference, render(True, half2=True)):
        maximum, relative = _errors(f"half2 {name}", ref, got)
        assert relative < 0.002
        if name == "image":
            assert maximum < 0.001


@pytest.mark.parametrize("sparse,compact,split,probes", [
    (False, False, False, False), (True, True, False, True),
    (False, True, True, True), (True, True, True, False),
])
def test_batched_raster_matches_deferred(gpu_device, sparse, compact, split, probes):
    dev = gpu_device
    if not all(dev.has_feature(f) for f in (spy.Feature.half, spy.Feature.atomic_float,
                                          spy.Feature.cooperative_matrix)):
        pytest.skip("Requires fast backward and cooperative matrices")
    width, height, count = 61, 45, 48
    params, target, cam = _scene_and_camera(width, height, count)
    rng = np.random.default_rng(42)
    rest = rng.uniform(-0.1, 0.1, (count, 45)).astype(np.float32)
    cameras = []
    for tx in (-0.3, 0.1, 0.7, -0.5):
        view = cam.view_matrix.copy()
        view[0, 3] = tx
        cameras.append(Camera(view_matrix=view, proj_matrix=cam.proj_matrix, image_size=cam.image_size))
    # Exercise splats visible only in the first pair and only in the second.
    params[0][:2] = [[2.3, 0.0, 3.2], [-2.3, 0.0, 3.2]]
    params[1][:2] = np.log(0.06)
    fields = []
    for index in range(4):
        field = dev.create_texture(type=spy.TextureType.texture_2d, width=width, height=height,
                                   format=spy.Format.rgba32_float, usage=spy.TextureUsage.shader_resource)
        pixels = np.zeros((height, width, 4), dtype=np.float32)
        pixels[:, :, 0] = rng.uniform(0.01, 1.0, (height, width)) * (index + 1)
        pixels[:, :, 2] = 0.2 * (index + 1)
        field.copy_from_numpy(pixels)
        fields.append(field)
    contexts = [
        IterationContextualVariables(
            hardness_value=1.0, sh_degree=3,
            densification_variables=DensificationProperties(
                track_blend_weight=sparse, structure_tensor_texture=field,
                structure_kwargs={"per_view_grad_thresh": 0.01, "pass_idx": index + 10}))
        for index, field in enumerate(fields)
    ]
    ctx = contexts[0]
    results = []
    for batched in (False, True):
        p = TrainingPipeline(
            dev, width, height, max_splats=65, max_sort_pairs=8192,
            raster_config=RasterConfig(fast_backward=True, coopmat_backward=True, fused_binning=True,
                                       fused_backward_adam=True, batched_raster=batched,
                                       compact_blend=compact, stub_batch_grads=batched,
                                       split_batch_pairs=split and batched),
            loss_config=LossConfig(ssim_window=3), appearance_config=AppearanceConfig(sh_degree=3),
            optimizer_config=OptimizerConfig(sparse_adam=sparse),
            densify_mode=DensificationMode.STRUCTURE_AWARE, structure_config=StructureConfig(probe_splitting=probes),
            batch_grad_accum=True)
        p.warm_pipelines()
        p.load_snapshot(*params, features_rest=rest)
        p.structure_densifier.clear_scores()
        p.densify_stats.clear()
        p.rasterizer.natural_vignetting = 0.4
        targets = [p.targets.create(np.roll(target, i * 5, axis=0)) for i in range(4)]
        views = list(zip(cameras, contexts, targets))
        if batched:
            g = p.buffers.gradients
            assert all(buf.shape[0] == 1 for buf in (*g.params.values(), g.screen_x, g.screen_y))
            assert p.buffers.sh.features_rest_grad.shape[0] >= 65 * 21
            assert not p._can_batch_raster(views[:2] + [(cam, ctx, targets[0])] * 3)
            assert not p._can_batch_raster([(cam, ctx, target), views[1]])
            with pytest.raises(RuntimeError, match="Gradient stubs"):
                p.train_step_batch_view(cam, lrs=AdamLRs(), contextual=ctx, first_view=True,
                                        last_view=False, total_pixels=2 * width * height)
        steps = []
        for step, n in enumerate((4, 2, 3, 4), start=1):
            p.train_step_batch(views[:n], lrs=AdamLRs(), total_pixels=float(n * width * height))
            p.runtime.wait_for_idle()
            expected_views = (1 if n == 3 else 2) if split else n
            assert p.rasterizer.last_views == (expected_views if batched else 1)
            assert p.iteration == step
            assert p.read_bin_debug()[0].sum() > 0
            assert not p.buffers.sort.stats.to_numpy()[1]
            assert not np.any(p.buffers.gradients.seed_aos.to_numpy())
            if batched:
                rows = expected_views * height
                assert np.isfinite(p.buffers.raster.output_image.to_numpy()[:rows]).all()
                assert np.isfinite(p.loss.image_gradient.to_numpy()[:rows]).all()
            steps.append((p.read_output_image(), p.loss.image_gradient.to_numpy()[:height].astype(np.float32),
                          p.primitives.read().view(np.float32), p.primitives.read_features_rest(count)))
        stats = p.buffers.densification
        eta = p.buffers.eta
        scores = [buf.to_numpy().copy() for buf in (eta.n_total, *eta.components.values())]
        assert scores[0].sum() > 0
        if probes:
            probes_seen = p.buffers.structure.probe_seen_high.to_numpy().copy()
            probes_grad = p.buffers.structure.probe_lossgrad.to_numpy().copy()
            assert probes_seen.sum() > 0 and probes_grad.sum() > 0
            scores.extend([probes_seen, probes_grad])
        if not batched:
            expected_scores = scores
        else:
            for i, (ref, got) in enumerate(zip(expected_scores, scores)):
                if 3 <= i < 6:
                    # Eta maxima are truncated to fixed point after projection.
                    assert np.max(np.abs(got.astype(np.int64) - ref)) <= 1
                elif ref.dtype == np.uint32:
                    np.testing.assert_array_equal(got, ref)
                else:
                    maximum, relative = _errors("probe_lossgrad", ref, got)
                    assert maximum < 0.0001 and relative < 0.0001
        results.append(steps)
        if not batched:
            expected_stats = [buf.to_numpy()[:count].copy() for buf in (
                stats.visibility_count, stats.grad_mean_2d_mag, stats.blend_weight)]
        else:
            for ref, buf in zip(expected_stats, (stats.visibility_count, stats.grad_mean_2d_mag,
                                                 stats.blend_weight)):
                np.testing.assert_allclose(buf.to_numpy()[:count], ref, rtol=1e-4, atol=1)
    for step, (ref, got) in enumerate(zip(*results)):
        for name, a, b in zip(("image", "dL_dC", "parameters", "SH"), ref, got):
            maximum, relative = _errors(f"step={step} {name}", a, b)
            assert relative < 0.001 and maximum < 0.002


def test_batch_capacity_and_depth_guard():
    options = dict(raster=RasterConfig(batched_raster=True, fused_binning=True),
                   loss=LossConfig(ssim_window=3), width=1237, height=822, max_batch=4,
                   max_splats=2_600_000, fused_adam=True, sh_degree=3, ppisp_view_count=0)
    assert batch_capacity(None, **options) == 4
    split = RasterConfig(batched_raster=True, fused_binning=True, split_batch_pairs=True)
    assert batch_capacity(None, **(options | {"raster": split, "width": 1600})) == 2
    for change in (dict(width=1600), dict(max_batch=5), dict(sh_degree=2),
                   dict(ppisp_view_count=1), dict(raster=RasterConfig(
                       batched_raster=True, fused_binning=True, fused_binning_depth_bits=7))):
        assert batch_capacity(None, **(options | change)) == 1


def test_stub_batch_requires_full_deferred_scratch(gpu_device):
    config = RasterConfig(fast_backward=True, fused_backward_adam=True, stub_batch_grads=True)
    for degree, batch in ((2, 4), (3, 5), (3, 1)):
        with pytest.raises(ValueError, match="Gradient stubs"):
            TrainingPipeline(gpu_device, 16, 16, max_splats=16, max_sort_pairs=1024, raster_config=config,
                             appearance_config=AppearanceConfig(sh_degree=degree),
                             batch_grad_accum=True, max_batch=batch)


def test_lpt_tile_schedule_is_bit_exact() -> None:
    dev = create_device(backend="vulkan", defines={"COMPOSITOR_HARDNESS_ONE": "1"})
    if not (dev.has_feature(spy.Feature.atomic_float) and dev.has_feature(spy.Feature.half)):
        return
    width, height, count = 61, 45, 96
    params, _, cam = _scene_and_camera(width, height, count)
    ctx = IterationContextualVariables(hardness_value=1.0, sh_degree=0,
                                       densification_variables=DensificationProperties())
    p = TrainingPipeline(
        dev, width, height, max_splats=128, max_sort_pairs=8192,
        raster_config=RasterConfig(mip_enabled=False, fast_backward=True, fused_binning=True, cluster_cull=False),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, l2_weight=2.0),
        appearance_config=AppearanceConfig(sh_degree=0),
        densify_mode=DensificationMode.NONE,
    )
    p.set_gaussians(*params)
    r = p.rasterizer
    with p.commands.recording("lpt_on"):
        r.record(cam, ctx)
    p.runtime.wait_for_idle()
    bc = r.raster.bucket_count.to_numpy()
    order = r.raster.tile_order.to_numpy()
    assert len(order) == r.num_tiles
    np.testing.assert_array_equal(np.sort(order), np.arange(r.num_tiles, dtype=np.uint32))
    capped = np.minimum(31, bc[order])
    assert np.all(capped[:-1] >= capped[1:])
    nb = int(r.raster.bucket_offset_total.to_numpy()[0])
    img_lpt = p.read_output_image().copy()
    cnt_lpt = r.raster.gaussian_count_per_pixel.to_numpy()[:height, :width].copy()
    cp_lpt = r.raster.raster_checkpoints.to_numpy()[:nb * 64].copy()

    with p.commands.recording("lpt_off"):
        r._dispatch(
            r._k.forward_fast, "forward_fast",
            thread_count=[r.num_tiles * 32, 1, 1],
            views=1, use_tile_order=0,
            blend_data=r.raster.blend_data.storage,
            tile_start=r.raster.tile_start.storage,
            tile_end=r.raster.tile_end.storage,
            sorted_gaussian_ids=r.sorted_values.storage,
            camera=r.camera_buffer,
            bucket_offsets=r.raster.bucket_offsets.storage,
            tile_order=r.raster.tile_order.storage,
            raster_checkpoints=r.raster.raster_checkpoints.storage,
            output_image=r.raster.output_image,
            gaussian_count_per_pixel=r.raster.gaussian_count_per_pixel,
        )
    p.runtime.wait_for_idle()
    np.testing.assert_array_equal(img_lpt, p.read_output_image())
    np.testing.assert_array_equal(cnt_lpt, r.raster.gaussian_count_per_pixel.to_numpy()[:height, :width])
    np.testing.assert_array_equal(cp_lpt, r.raster.raster_checkpoints.to_numpy()[:nb * 64])
