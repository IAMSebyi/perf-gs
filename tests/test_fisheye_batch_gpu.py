# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.
"""GPU cross-check of the grouped gradient against independent backward passes."""
import numpy as np
import pytest
from _pipeline_testkit import TestPipeline
from test_gradients import _scene
from trainer.backend.compute.device import create_device
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.config.config import AdamLRs, AppearanceConfig, IterationContextualVariables, LossConfig
from trainer.data.dataset import simple_camera


@pytest.mark.parametrize('backend', ['vulkan', 'd3d12'])
@pytest.mark.parametrize('streamed', [False, True])
def test_grouped_gradients_match_individual_views(backend, streamed):
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f'backend unavailable: {exc}')
    def setup():
        p = TestPipeline(device=device, width=24, height=24, max_splats=16,
                         appearance_config=AppearanceConfig(sh_degree=1),
                         loss_config=LossConfig(ssim_weight=0.0))
        p.set_primitive_from_numpy(**_scene())
        return p
    from trainer.backend.render.fisheye_batch import FisheyeGradientAccumulator
    ref, grouped = setup(), setup()
    ref_acc = FisheyeGradientAccumulator(ref)
    context = IterationContextualVariables(hardness_value=1., sh_degree=1)
    views = []
    for x in (-.25, -.125, .0, .125, .25):
        cam = simple_camera(width=24, height=24, eye=(x, 0., 0.),
                            target=(0., 0., 3.), up=(0., 1., 0.), fovy_degrees=60.)
        image = np.ones((24, 24, 3), np.float32) * (.65 + .2*x)
        views.append((cam, image))
    sums = {name: np.zeros(16, dtype=np.int64) for name in ref.buffers.gradients.params}
    dtype = fixed_point_format(ref.slang_session).dtype
    rest_sum = np.zeros((16 * ref.buffers.sh.feat_uints, 2), dtype=np.float32)
    for cam, image in views:
        ref.targets.select(ref.targets.create(image))
        with ref.commands.recording('reference'):
            ref.record_forward(cam, context)
            ref.record_loss(context)
            ref.record_backward(context, sh_gradient_float=ref_acc.rest_face)
        device.wait_for_idle()
        for name, buf in ref.buffers.gradients.params.items():
            sums[name] += np.frombuffer(buf.to_numpy().tobytes(), dtype=dtype).astype(np.int64)[:16]
        face = ref_acc.rest_face.to_numpy().reshape(16, ref.buffers.sh.feat_uints, 2)
        from trainer.backend.compute.execution import CLUSTER_SIZE
        visible = ref.buffers.raster.cluster_visible.to_numpy().reshape(-1)
        for gid in range(len(_scene()["means"])):
            if visible[gid // CLUSTER_SIZE]:
                rest_sum.reshape(16, -1, 2)[gid] += face[gid]
        ref.optimizer.zero_grad()
        device.wait_for_idle()
    batch = [(cam, grouped.targets.pack(image) if streamed else grouped.targets.create(image),
              False, context) for cam, image in views]
    grouped.train_fisheye_batch(batch, lrs=AdamLRs())
    device.wait_for_idle()
    assert grouped.optimizer.step_count == 1
    rest_actual = grouped._fisheye_accumulator.rest.to_numpy().reshape(-1, 2)
    np.testing.assert_allclose(rest_actual, rest_sum, atol=1e-5)
    for name, buf in grouped._fisheye_accumulator.sums.items():
        got = np.frombuffer(buf.to_numpy().tobytes(), dtype=dtype).astype(np.int64)[:16]
        np.testing.assert_array_equal(got, sums[name], err_msg=name)


@pytest.mark.parametrize('backend', ['vulkan', 'd3d12'])
def test_single_view_group_matches_existing_step(backend):
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f'backend unavailable: {exc}')
    def setup():
        p = TestPipeline(device=device, width=24, height=24, max_splats=16,
                         appearance_config=AppearanceConfig(sh_degree=1),
                         loss_config=LossConfig(ssim_weight=.2))
        p.set_primitive_from_numpy(**_scene())
        return p
    normal, grouped = setup(), setup()
    camera = simple_camera(width=24, height=24, eye=(0., 0., 0.),
                           target=(0., 0., 3.), up=(0., 1., 0.), fovy_degrees=60.)
    image = np.ones((24, 24, 3), np.float32) * .7
    normal.targets.select(normal.targets.create(image))
    batch = [(camera, grouped.targets.create(image), False,
              IterationContextualVariables(hardness_value=1., sh_degree=1))]
    for _ in range(2):
        normal.train_step(camera, active_sh_degree=1)
        grouped.train_fisheye_batch(batch, lrs=AdamLRs())
    device.wait_for_idle()
    assert normal.optimizer.step_count == grouped.optimizer.step_count == 2
    np.testing.assert_allclose(normal.primitives.read().view(np.float32),
                               grouped.primitives.read().view(np.float32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(normal.primitives.read_features_rest(3),
                               grouped.primitives.read_features_rest(3), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('backend', ['vulkan', 'd3d12'])
def test_grouped_pruning_scores_all_faces_and_masks(backend):
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f'backend unavailable: {exc}')
    def setup():
        p = TestPipeline(device=device, width=24, height=24, max_splats=16,
                         appearance_config=AppearanceConfig(sh_degree=1),
                         loss_config=LossConfig(ssim_weight=0.0))
        p.set_primitive_from_numpy(**_scene())
        return p
    reference, grouped = setup(), setup()
    context = IterationContextualVariables(hardness_value=1., sh_degree=1)
    batch = []
    reference.densify_stats.clear()
    for i, x in enumerate((-.4, .4)):
        camera = simple_camera(width=24, height=24, eye=(x, 0., 0.),
                               target=(0., 0., 3.), up=(0., 1., 0.), fovy_degrees=60.)
        image = np.ones((24, 24, 4), np.float32) * .7
        image[..., 3] = 0. if i == 0 else 1.
        target = reference.targets.create(image)
        reference.render(camera)
        reference.removal_pruner.record(101, 1., target=target, masked=True)
        reference.runtime.wait_for_idle()
        batch.append((camera, grouped.targets.create(image), True, context))
    expected = reference.buffers.densification.blend_weight.to_numpy().copy()
    grouped.train_fisheye_batch(batch, lrs=AdamLRs(), removal_step=101, reset_removal=True)
    grouped.runtime.wait_for_idle()
    actual = grouped.buffers.densification.blend_weight.to_numpy().copy()
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual != 0)


@pytest.mark.parametrize('backend', ['vulkan', 'd3d12'])
def test_sh_batch_preserves_gradients_beyond_fp16_range(backend):
    from trainer.backend.render.fisheye_batch import FisheyeGradientAccumulator
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f'backend unavailable: {exc}')
    pipeline = TestPipeline(device=device, width=24, height=24, max_splats=16,
                            appearance_config=AppearanceConfig(sh_degree=1))
    pipeline.set_primitive_from_numpy(**_scene())
    acc = FisheyeGradientAccumulator(pipeline)
    pipeline.buffers.raster.cluster_visible.copy_from_numpy(np.ones(acc.clusters, dtype=np.uint32))
    for first in (True, False):
        acc.rest_face.copy_from_numpy(np.full((acc.rest_count, 2), 100000., dtype=np.float32))
        with pipeline.commands.recording('accumulate_large_sh'):
            acc.accumulate(first=first)
        pipeline.runtime.wait_for_idle()
    rest = acc.rest.to_numpy().reshape(16, pipeline.buffers.sh.feat_uints, 2)
    np.testing.assert_array_equal(rest[:len(_scene()["means"])], 200000.)
    np.testing.assert_array_equal(rest[len(_scene()["means"]):], 0.)
    before = pipeline.primitives.read_features_rest(3).copy()
    old_visible = pipeline.optimizer._cluster_visible
    pipeline.optimizer._cluster_visible = acc.visible
    try:
        with pipeline.commands.recording('large_sh_adam'):
            pipeline.optimizer.record(AdamLRs(), 1, pixels_per_step=2 * 24 * 24,
                                      rest_gradient_float=acc.rest)
        pipeline.runtime.wait_for_idle()
    finally:
        pipeline.optimizer._cluster_visible = old_visible
    after = pipeline.primitives.read_features_rest(3)
    assert np.isfinite(after).all()
    assert np.any(after != before)
