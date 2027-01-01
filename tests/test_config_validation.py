# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fail-fast config validation and the schedule's zero-interval guard.

An invalid combination fails with a readable ``ConfigError`` before any GPU
allocation, instead of a ``ZeroDivisionError`` deep in the schedule or an empty
train split that silently trains on nothing; the CLI defaults pass.
"""

from __future__ import annotations

import pytest

from trainer.config.resolve import RunConfig
from trainer.config.validation import ConfigError, validate_training_config
from trainer.frontend.cli import build_parser
from trainer.frontend.schedule import TrainingSchedule


def _args(**overrides):
    args = build_parser().parse_args([])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def _validate(args, *, n_cams=10, n_train=9, n_test=1):
    validate_training_config(args, n_cams=n_cams, n_train=n_train, n_test=n_test)


@pytest.mark.parametrize("mode", ["none", "simple", "structure_aware"])
def test_defaults_pass_in_every_mode(mode) -> None:
    _validate(_args(densify_mode=mode))


@pytest.mark.parametrize("overrides", [
    {"iters": 0},
    {"max_splats": 0},
    {"densify_every": 0},
    {"densify_from": -1},
    {"densify_from": 2000, "densify_to": 1000},
    {"compact_box_mult": 0.0},
    {"compact_box_mult": 1.1},
    {"compact_box_until": -1},
    {"ssim_window_until": -1},
    {"ssim_window_until": 100},
    {"optimizer_prune_fraction": -0.1},
    {"optimizer_prune_fraction": 1.0},
    {"optimizer_prune_fraction": 0.1, "densify_mode": "simple"},
    {"ema_decay": -0.1},
    {"ema_decay": 1.0},
    {"fused_binning_depth_bits": 0},
    {"fused_binning_depth_bits": 25},
    {"screen_grad_every": 0},
    {"sad_eta_low": -0.1},
    {"sad_eta_low": 1.0, "sad_eta_high": 1.0},
    {"batch_sizes": [4, 2], "batch_size_until": []},
    {"batch_sizes": [0, 2], "batch_size_until": [500]},
    {"batch_sizes": [4, 2, 1], "batch_size_until": [500, 400]},
])
def test_fatal_scalar_combinations_raise(overrides) -> None:
    with pytest.raises(ConfigError):
        _validate(_args(**overrides))


def test_raster_options_validate_deferred_requirements() -> None:
    args = build_parser().parse_args([
        "--fast-backward", "--fused-backward-adam", "--fused-binning", "--ssim-window", "3",
        "--sh-degree", "3", "--image-residency", "gpu", "--batch-sizes", "4", "2",
        "--batch-size-until", "500", "--stub-batch-grads", "--batched-raster", "--compact-blend",
        "--split-batch-pairs", "--half2-fwd-ssim",
    ])
    _validate(args)
    raster = RunConfig.from_args(args, 1.0).raster
    assert raster.batched_raster and raster.compact_blend and raster.stub_batch_grads
    assert raster.split_batch_pairs and raster.half2_fwd_ssim
    for changes in ({"batched_raster": False}, {"ssim_window": 11}, {"batch_sizes": [5, 2]}, {"sh_degree": 2}, {"ppisp": True}, {"image_residency": "stream"},
                    {"splat_kernel": "opaque_core"}, {"stbn_pixel_fraction": 0.5}, {"splat_profile_power": 1.5}):
        with pytest.raises(ConfigError):
            _validate(type(args)(**(vars(args) | changes)))


def test_zero_structure_cadence_raises_only_on_structure_mode() -> None:
    # sad_structure_every / sad_accum_every are modulo divisors on the
    # structure-aware path, so 0 is fatal there...
    with pytest.raises(ConfigError):
        _validate(_args(densify_mode="structure_aware", sad_structure_every=0))
    with pytest.raises(ConfigError):
        _validate(_args(densify_mode="structure_aware", sad_accum_every=0))
    # ...but irrelevant when structure-aware densify is not selected.
    _validate(_args(densify_mode="simple", sad_structure_every=0))


def test_empty_train_split_raises() -> None:
    with pytest.raises(ConfigError):
        _validate(_args(), n_cams=0, n_train=0, n_test=0)


def test_empty_holdout_raises_only_when_eval_on() -> None:
    with pytest.raises(ConfigError):
        _validate(_args(eval_holdout=1), n_cams=5, n_train=5, n_test=0)
    # eval off => no test views is fine (all cams are trained + evaluated).
    _validate(_args(eval_holdout=0), n_cams=5, n_train=5, n_test=0)


def test_schedule_preview_survives_zero_reset_every() -> None:
    # Regression: the preview-buffering modulo used to divide by reset_every, so
    # reset_every=0 (resets disabled) raised ZeroDivisionError. It is now
    # guarded — all previews fall back to the +50 offset.
    cfg = RunConfig.from_args(_args(reset_every=0, preview_every=1000), 1.0).schedule
    sched = TrainingSchedule(cfg)
    fired = [it for it in range(1, cfg.iterations + 1)
             if sched.events_at(it).preview]
    assert 1050 in fired  # 1000 + 50 (no +350 since resets are disabled)


def test_optimizer_prune_iters_validation() -> None:
    base = dict(densify_mode="structure_aware", densify_from=40, densify_to=700,
                densify_every=40, sad_structure_every=200, reset_every=0)
    _validate(_args(**base, optimizer_prune_fraction=0.25, optimizer_prune_iters=[500, 750]))
    _validate(_args(**base, optimizer_prune_fraction=0.25, optimizer_prune_iters=[400, 750]))
    with pytest.raises(ConfigError):
        _validate(_args(**base, optimizer_prune_fraction=0.0, optimizer_prune_iters=[500, 750]))
    with pytest.raises(ConfigError):
        _validate(_args(**base, optimizer_prune_fraction=0.25, optimizer_prune_iters=[0, 500]))
    with pytest.raises(ConfigError):
        _validate(_args(**base, optimizer_prune_fraction=0.25, optimizer_prune_iters=[480, 750]))
