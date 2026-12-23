# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    AdamResources,
    GradientResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from trainer.common.sh import sh_rest_coeffs

from trainer.config.config import OptimizerConfig

if TYPE_CHECKING:
    import slangpy as spy

    from trainer.config.config import AdamLRs


class AdamOptimizer(ComputePass):
    """Owns the Adam dispatches, the moments and the bias-correction step count."""

    KERNELS = {
        "prepare_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "adam": ("optimizers/adam.slang", "adamStep"),
        "adam_rest": ("optimizers/adam.slang", "adamStepRest"),
        "clear_state": ("optimizers/grad_utils.slang", "clearAdamState"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 gradients: GradientResources, sh: SphericalHarmonicsResources | None,
                 cluster_visible: spy.NDBuffer, capacity: int,
                 width: int, height: int,
                 config: OptimizerConfig | None = None) -> None:
        super().__init__(commands, kernels)
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._capacity = capacity
        self._pixels = float(width * height)
        self.config = config or OptimizerConfig()
        self.step_count = 0

    def reset(self) -> None:
        self.step_count = 0

    def record(self, lrs: AdamLRs, sh_degree: int, *,
               pixels_per_step: float | None = None,
               opacity_entropy_weight: float | None = None,
               scale_reg_decoupled: float | None = None) -> None:
        cfg = self.config
        pixels = self._pixels if pixels_per_step is None else pixels_per_step
        w_entropy = cfg.opacity_entropy if opacity_entropy_weight is None else opacity_entropy_weight
        w_scale = cfg.scale_reg_decoupled if scale_reg_decoupled is None else scale_reg_decoupled
        self.step_count += 1
        bc1 = 1.0 - cfg.beta1 ** float(self.step_count)
        bc2 = 1.0 - cfg.beta2 ** float(self.step_count)
        count = self._primitive.active_count
        args = self._adam.dispatch_args

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.adam, "adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                **self._gradients.param_kwargs(),
                cluster_visible=self._cluster_visible.storage,
                cfg={
                    "lr_mean": lrs.mean,
                    "lr_scale": lrs.scale,
                    "lr_rot": lrs.rot,
                    "lr_opacity": lrs.opacity,
                    "lr_color": lrs.color,
                    "bias_correction1": bc1,
                    "bias_correction2": bc2,
                    "beta1": cfg.beta1,
                    "beta2": cfg.beta2,
                    "eps": cfg.eps,
                    "w_opacity_entropy": float(w_entropy),
                    "w_scale_decoupled": float(w_scale),
                    "step": self.step_count,
                },
                pixels_per_step=pixels)

        if self._sh is None:
            return
        rest_floats = self._sh.rest_floats
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        with self._marker_group("adam_rest"):
            self._dispatch_indirect(self._k.adam_rest, "adam_rest", args,
                features_rest=self._sh.features_rest.storage,
                features_rest_grad=self._sh.features_rest_grad.storage,
                adam_rest=self._sh.adam_rest.storage,
                num_gaussians_counter=count.storage,
                cluster_visible=self._cluster_visible.storage,
                lr_rest=lrs.sh_rest,
                bias_correction1=bc1,
                bias_correction2=bc2,
                beta1=cfg.beta1,
                beta2=cfg.beta2,
                eps=cfg.eps,
                pixels_per_step=pixels,
                rest_floats=rest_floats,
                active_rest_floats=active_rest,
                max_splats=self._capacity,
                step=self.step_count)

    def clear_state(self) -> None:
        """Zero every moment (after a wholesale parameter replacement)."""
        self._dispatch(self._k.clear_state, "clear_adam_state",
            thread_count=[self._capacity, 1, 1],
            adam_state=self._adam.state.storage,
            max_splats=self._capacity)
        if self._sh is not None:
            count = self._capacity * self._sh.moment_planes
            self._dispatch(self._k.clear_uint, "clear_adam_rest",
                thread_count=[count, 1, 1],
                buffer=self._sh.adam_rest.storage, count=count)

    def zero_grad(self) -> None:
        """Zero the parameter gradients and 2D seeds, for isolated forward/backward probes.

        Training steps never need it: projection and Adam reset what they consume.
        """
        for buffer in (*self._gradients.params.values(), *self._gradients.seeds.values()):
            self._dispatch(self._k.clear_grad, "grad_clear",
                thread_count=[self._capacity, 1, 1],
                grad_buffer=buffer.storage,
                max_splats=self._capacity)
        if self._gradients.seed_aos is not None:
            count = self._capacity * 12
            self._dispatch(self._k.clear_uint, "seed_aos_clear",
                thread_count=[count, 1, 1],
                buffer=self._gradients.seed_aos.storage,
                count=count)
