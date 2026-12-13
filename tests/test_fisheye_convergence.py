# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.
from types import SimpleNamespace
import numpy as np
import pytest
from trainer.frontend.evaluation.evaluation import eval_test_psnr_srgb
from trainer.frontend.schedule import ConvergenceMonitor


def test_convergence_psnr_excludes_invalid_pixels():
    target = np.ones((4, 4, 4), np.float32)
    target[..., :3] = .5
    target[:, :2, 3] = 0.
    rendered = np.ones((4, 4, 4), np.float32)
    rendered[..., :3] = .5
    rendered[:, :2, :3] = 0.
    pipeline = SimpleNamespace(runtime=SimpleNamespace(wait_for_idle=lambda: None),
        primitives=SimpleNamespace(count=lambda: 1), render=lambda camera: None,
        read_output_image=lambda: rendered)
    scene = SimpleNamespace(images=[SimpleNamespace(camera=None, remap=SimpleNamespace(valid_mask=True))])
    score, _ = eval_test_psnr_srgb(pipeline, scene, [0], [target])
    assert score > 90
    target[..., 3] = 0.
    with pytest.raises(ValueError, match='No valid pixels'):
        eval_test_psnr_srgb(pipeline, scene, [0], [target])


def test_source_sampling_controls_convergence_interval():
    monitor = ConvergenceMonitor(list(range(11020)), 3500, sample_count=2204)
    assert monitor.interval == 8816
    assert monitor.due(3500) and monitor.due(12316)
