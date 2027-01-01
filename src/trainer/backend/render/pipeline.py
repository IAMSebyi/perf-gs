# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training pipeline: composes the GPU components and records one training step."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.device import SHADERS_DIR, create_slang_session
from trainer.backend.compute.execution import TILE_AREA, TILE_HEIGHT, TILE_WIDTH
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.densify.morton import MortonReorder
from trainer.backend.densify.opacity import OpacityReset
from trainer.backend.densify.removal import RemovalPruner
from trainer.backend.densify.simple_densifier import SimpleDensifier
from trainer.backend.densify.statistics import DensifyStatistics
from trainer.backend.densify.structure_densifier import StructureDensifier
from trainer.backend.memory import buffers
from trainer.backend.memory.arena import ArenaCommitter
from trainer.backend.memory.primitive_io import PrimitiveIO, gaussian_records
from trainer.backend.optimize.adam import AdamOptimizer
from trainer.backend.optimize.regularization import Regularizer
from trainer.backend.render.backward import RasterBackward
from trainer.backend.render.losses import ImageLoss
from trainer.backend.render.mip_filter import MipFilter
from trainer.backend.render.ppisp import Ppisp
from trainer.backend.render.rasterizer import Rasterizer
from trainer.backend.render.stbn_mask import StbnMask
from trainer.backend.render.targets import TargetImages
from trainer.common.sh import sh_degree_from_rest_floats, sh_rest_coeffs
from trainer.config.config import (
    AdamLRs,
    AppearanceConfig,
    IterationContextualVariables,
    LossConfig,
    OptimizerConfig,
    RasterConfig,
    RegularizationConfig,
    StbnConfig,
    StructureConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _module_for_reflection(device: spy.Device,
                           session: spy.SlangSession | None = None) -> spy.Module:
    """The shared-layout module whose struct types size the buffers (bf16 Adam changes them)."""
    session = device.slang_session if session is None else session
    return spy.Module(session.load_module(str(SHADERS_DIR / "common" / "types.slang")))


def default_sort_pairs(max_splats: int, viewer_only: bool = False) -> int:
    """Sort-pair capacity for ``max_splats``; pairs past it are dropped (and counted)."""
    if viewer_only:
        return min(12_000_000, max(2_000_000, max_splats * 6))
    # A splat may overlap many tiles even when the population fits its growth budget.
    return max(buffers.DEFAULT_MAX_SORT_PAIRS, max_splats * 6)


def resolve_fast_modes(
    device: spy.Device,
    raster_config: RasterConfig,
    regularization_config: RegularizationConfig,
    stbn_config: StbnConfig,
    *,
    use_persplat_backward: bool = True,
    use_flat_bucket_backward: bool = True,
) -> tuple[bool, bool, bool]:
    """Return ``(fast_backward, coopmat_backward, fused_backward_adam)`` supported on ``device``."""
    fast_backward = (
        bool(raster_config.fast_backward)
        and use_persplat_backward
        and use_flat_bucket_backward
        and not stbn_config.enabled
        and device.has_feature(spy.Feature.atomic_float)
        and device.has_feature(spy.Feature.half)
    )
    coopmat_backward = (
        fast_backward
        and bool(raster_config.coopmat_backward)
        and device.has_feature(spy.Feature.cooperative_matrix)
    )
    fused_backward_adam = (
        fast_backward
        and bool(raster_config.fused_backward_adam)
        and regularization_config.opacity_weight == 0.0
        and regularization_config.scale_weight == 0.0
    )
    return fast_backward, coopmat_backward, fused_backward_adam


def batch_capacity(module: spy.Module, *, raster: RasterConfig, loss: LossConfig,
                   width: int, height: int, max_batch: int, max_splats: int,
                   fused_adam: bool, sh_degree: int, ppisp_view_count: int) -> int:
    """The atlas, seed slices and tile scans must all fit the same dispatch."""
    if not (raster.batched_raster and raster.fused_binning and fused_adam
            and not ppisp_view_count and sh_degree == 3 and 2 <= max_batch <= 4
            and loss.ssim_window == 3 and loss.ssim_weight > 0
            and raster.fused_binning_depth_bits >= 8):
        return 1
    if raster.split_batch_pairs and max_batch == 4:
        max_batch = 2
    tile_count = buffers.ceil_div(width, TILE_WIDTH) * buffers.ceil_div(height, TILE_HEIGHT)
    if (tile_count * max_batch > 65535 or height * max_batch > 16384
            or width > 16384 or max_splats > 65535 * 256 or max_splats < max_batch):
        return 1
    return max_batch


def estimate_pipeline_bytes(module: spy.Module, *, max_splats: int, width: int,
                            height: int, sh_degree: int, structure_aware: bool = False,
                            viewer_only: bool = False, max_sort_pairs: int | None = None,
                            ppisp_view_count: int = 0, ssim_window: int = 11,
                            structure_probes: bool = False,
                            fast_backward: bool = False,
                            fused_backward_adam: bool = False,
                            batch_grad_accum: bool = False,
                            batch_views: int = 1,
                            half_gradients: bool = False,
                            stub_batch_grads: bool = False,
                            ema_tail: bool = False) -> int:
    """Base GPU bytes a pipeline of this shape allocates (no GPU work)."""
    sizes = {"max_splats": max_splats, "width": width, "height": height,
             "max_sort_pairs": max_sort_pairs or default_sort_pairs(max_splats, viewer_only),
             "sh_rest_floats": sh_rest_coeffs(sh_degree) * 3}
    if not viewer_only:
        sizes["structure_aware"] = structure_aware
        sizes["ppisp_view_count"] = ppisp_view_count
        sizes["ssim_window"] = ssim_window
        sizes["structure_probes"] = structure_probes
        sizes["fast_backward"] = fast_backward
        sizes["fused_backward_adam"] = fused_backward_adam
        sizes["batch_grad_accum"] = batch_grad_accum
        sizes["batch_views"] = batch_views
        sizes["half_gradients"] = half_gradients
        sizes["stub_batch_grads"] = stub_batch_grads
        sizes["ema_tail"] = ema_tail
    return buffers.estimate_allocation_bytes(module, viewer_only=viewer_only, **sizes)


class TrainingPipeline:
    """Owns the GPU resources and components of one scene at one resolution.

    ``viewer_only`` builds just the forward path, for the live viewer. ``slang_session``
    carries the shader specialization (default: the device's own).
    """

    def __init__(
        self,
        device: spy.Device,
        width: int,
        height: int,
        max_splats: int = 500_000,
        max_sort_pairs: int | None = None,
        gpu_lock: contextlib.AbstractContextManager | None = None,
        raster_config: RasterConfig | None = None,
        loss_config: LossConfig | None = None,
        regularization_config: RegularizationConfig | None = None,
        appearance_config: AppearanceConfig | None = None,
        stbn_config: StbnConfig | None = None,
        viewer_only: bool = False,
        initial_state: dict | None = None,
        use_persplat_backward: bool = True,
        use_flat_bucket_backward: bool = True,
        densify_mode: DensificationMode = DensificationMode.SIMPLE,
        slang_session: spy.SlangSession | None = None,
        ppisp_views: Sequence[int] = (),
        optimizer_config: OptimizerConfig | None = None,
        structure_config: StructureConfig | None = None,
        batch_grad_accum: bool = False,
        max_batch: int = 4,
    ) -> None:
        self.device = device
        self.slang_session = device.slang_session if slang_session is None else slang_session
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.runtime = GpuRuntime(device, self.gpu_lock)
        self.commands = CommandRecorder(self.runtime)
        self.width = width
        self.height = height
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only)
        self.viewer_only = viewer_only

        if raster_config is None and initial_state and "mip_kernel_size" in initial_state:
            raster_config = RasterConfig(mip_enabled=True, kernel_size=initial_state["mip_kernel_size"])
        raster_config = raster_config or RasterConfig()
        if viewer_only and raster_config.cluster_cull:
            raster_config = replace(raster_config, cluster_cull=False)
        self.raster_config = raster_config
        # Direct API callers can opt in without having to construct a Slang session.
        defines = dict(self.slang_session.desc.compiler_options.defines)
        requested = dict(defines)
        if raster_config.compact_blend:
            requested["COMPACT_BLEND"] = "1"
        if raster_config.half2_fwd_ssim:
            requested["HALF2_FWD"] = "1"
        if requested != defines:
            self.slang_session = create_slang_session(device, requested)
        self.kernels = KernelLibrary(device, self.slang_session)
        self.shared_data_module = _module_for_reflection(device, self.slang_session)
        self.loss_config = loss_config or LossConfig()
        self.regularization_config = regularization_config or RegularizationConfig()
        self.optimizer_config = optimizer_config or OptimizerConfig()
        self.structure_config = structure_config or StructureConfig()
        rest = (initial_state or {}).get("features_rest")
        if appearance_config is None and rest is not None and "active_sh_degree" in initial_state:
            appearance_config = AppearanceConfig(sh_degree=sh_degree_from_rest_floats(rest.shape[1]))
        self.appearance_config = appearance_config or AppearanceConfig()
        self.stbn_config = stbn_config or StbnConfig()
        self.use_persplat_backward = use_persplat_backward
        self.use_flat_bucket_backward = use_flat_bucket_backward
        if not viewer_only and self.raster_config.fused_binning and not self.use_persplat_backward:
            raise ValueError(
                "fused_binning requires use_persplat_backward=True "
                "(per-pixel backward reads projected_2d which fused binning skips when write_structure_data=0)"
            )
        self._sh_rest_floats = sh_rest_coeffs(self.appearance_config.sh_degree) * 3
        self._structure_aware = densify_mode == DensificationMode.STRUCTURE_AWARE
        self._structure_probes = self._structure_aware and self.structure_config.probe_splitting
        if viewer_only:
            self._fast_backward = self._coopmat_backward = self._fused_backward_adam = False
        else:
            self._fast_backward, self._coopmat_backward, self._fused_backward_adam = resolve_fast_modes(
                device, self.raster_config, self.regularization_config, self.stbn_config,
                use_persplat_backward=self.use_persplat_backward,
                use_flat_bucket_backward=self.use_flat_bucket_backward,
            )
            if self.raster_config.fast_backward and not self._fast_backward:
                print("[fast-backward] unsupported for this run/device; falling back to per-bucket backward")
            if self.raster_config.coopmat_backward and not self._coopmat_backward:
                print("[coopmat-backward] unsupported for this run/device; using WaveActiveSum fast backward")
            if self.raster_config.fused_backward_adam and not self._fused_backward_adam:
                print("[fused-backward-adam] requires --fast-backward and zero opacity/scale reg; using separate passes")
        self._ppisp_views = () if viewer_only else tuple(ppisp_views)
        self._batch_grad_accum = bool(batch_grad_accum) and not viewer_only
        self._ema_tail = (self.optimizer_config.ema_decay > 0.0) and not viewer_only
        self._stub_batch_grads = raster_config.stub_batch_grads and not viewer_only
        if self._stub_batch_grads and not (
                self._batch_grad_accum and 2 <= max_batch <= 4 and self._fused_backward_adam
                and not self._ppisp_views and (self._sh_rest_floats + 1) // 2 >= 21):
            raise ValueError("Gradient stubs require deferred SH degree 3, fused Adam, no PPISP and batches of 2..4")
        if not viewer_only and "HALF2_FWD" in requested:
            if self.loss_config.ssim_window != 3 or self.loss_config.ssim_weight <= 0:
                raise ValueError("Half2 forward and SSIM require positive 3x3 SSIM")
            if (not self._fast_backward or int(requested.get("SPLAT_KERNEL", "0")) != 0
                    or float(requested.get("SPLAT_PROFILE_POWER", "1")) != 1.0):
                raise ValueError("Half2 forward and SSIM require fast Gaussian backward")
        if not viewer_only and "COMPACT_BLEND" in requested:
            if not self._fast_backward or int(requested.get("SPLAT_KERNEL", "0")) != 0:
                raise ValueError("Compact blend requires fast Gaussian backward on this device")
        if raster_config.split_batch_pairs and not raster_config.batched_raster:
            raise ValueError("Split batch pairs require batched raster")
        self._batch_views = batch_capacity(
            self.shared_data_module, raster=raster_config, loss=self.loss_config,
            width=width, height=height, max_batch=max_batch if self._batch_grad_accum else 1,
            max_splats=max_splats, fused_adam=self._fused_backward_adam,
            sh_degree=self.appearance_config.sh_degree, ppisp_view_count=len(self._ppisp_views))

        self._split_pairs = raster_config.split_batch_pairs and max_batch == 4 and self._batch_views == 2
        self.stbn = (StbnMask.disabled(device) if viewer_only
                     else StbnMask.for_config(device, self.stbn_config))
        self.buffers = self._allocate()
        sess_defines = buffers._session_defines(self.shared_data_module) or {}
        if not viewer_only and ("SH_ADAM_FP8" in sess_defines or "MAIN_ADAM_FP8" in sess_defines):
            if not device.has_feature(spy.Feature.float8):
                raise RuntimeError("FP8 Adam flags require device support for Feature.float8")
        self._build_components()

        # Render state of the last training step; renders outside one inherit it.
        self.active_sh_degree = 0
        self.extinction_hardness = 1.0

        if initial_state is not None:
            self.load_snapshot(**initial_state)
            if not self.viewer_only:
                self.optimizer.zero_grad()
                self.densify_stats.clear()
        elif self.ppisp is not None:
            self.ppisp.reset()
        if self.structure_densifier is not None:
            self.structure_densifier.clear_scores()
        if self._fast_backward and self.buffers.gradients.seed_aos is not None:
            count = int(self.buffers.gradients.seed_aos.shape[0])
            with self.commands.recording("clear_seed_aos"):
                self.commands.dispatch(
                    self.kernels.kernel(*AdamOptimizer.KERNELS["clear_uint"]),
                    "clear_seed_aos",
                    thread_count=[count, 1, 1],
                    buffer=self.buffers.gradients.seed_aos.storage,
                    count=count,
                )
        self._all_visible = self.buffers.all_visible

    def _allocation_sizes(self) -> dict:
        sizes = dict(max_splats=self.max_splats, width=self.width, height=self.height,
                     max_sort_pairs=self.max_sort_pairs, sh_rest_floats=self._sh_rest_floats)
        if not self.viewer_only:
            sizes["structure_aware"] = self._structure_aware
            sizes["ppisp_view_count"] = len(self._ppisp_views)
            sizes["ssim_window"] = 11 if self.loss_config.needs_ssim_maps else 3
            sizes["structure_probes"] = self._structure_probes
            sizes["fast_backward"] = self._fast_backward
            sizes["fused_backward_adam"] = self._fused_backward_adam
            sizes["batch_grad_accum"] = self._batch_grad_accum
            sizes["batch_views"] = self._batch_views
            sizes["half_gradients"] = self.raster_config.half2_fwd_ssim and self.loss_config.alpha_weight == 0
            sizes["stub_batch_grads"] = self._stub_batch_grads
            sizes["ema_tail"] = self._ema_tail
        return sizes

    def _allocate(self) -> buffers.GaussianBuffers:
        sizes = self._allocation_sizes()
        planned = buffers.estimate_allocation_bytes(
            self.shared_data_module, viewer_only=self.viewer_only, **sizes)
        role = "viewer" if self.viewer_only else "trainer"
        print(f"[memory] {role} base GPU resources: {planned / 1024**3:.2f} GiB "
              "(sampler resources and driver overhead excluded)")
        allocate = buffers.allocate_viewer if self.viewer_only else buffers.allocate
        return allocate(device=self.device, shared_data_module=self.shared_data_module, **sizes)

    def _build_components(self) -> None:
        b, commands, kernels = self.buffers, self.commands, self.kernels
        capacity = self.max_splats
        self.scan = PrefixScan(commands, kernels, b.scan)
        self.sort = RadixSort(commands, kernels, b.sort)
        self.primitives = PrimitiveIO(commands, kernels, b.primitive, capacity, b.sh)
        self.rasterizer = Rasterizer(
            self.device, commands, kernels, primitive=b.primitive, raster=b.raster,
            sh=b.sh, scan=self.scan, sort=self.sort, config=self.raster_config,
            width=self.width, height=self.height, num_tiles_x=b.num_tiles_x,
            num_tiles_y=b.num_tiles_y, capacity=capacity,
            fast_forward=self._fast_backward)
        self.targets = self.loss = self.backward = self.regularizer = None
        self.optimizer = self.densify_stats = self.mip_filter = self.opacity_reset = None
        self.simple_densifier = self.structure_densifier = self.morton = None
        self.removal_pruner = None
        self.ppisp = None
        if self.viewer_only:
            return

        visible = b.raster.cluster_visible
        self.targets = TargetImages(self.device, commands, b.loss.target_image,
                                    self.width, self.height)
        self.loss = ImageLoss(commands, kernels, resources=b.loss, width=self.width,
                              height=self.height, config=self.loss_config)
        if b.ppisp is not None:
            self.ppisp = Ppisp(commands, kernels, resources=b.ppisp, width=self.width,
                              height=self.height, views=self._ppisp_views)
        self.backward = RasterBackward(
            commands, kernels, rasterizer=self.rasterizer, primitive=b.primitive,
            raster=b.raster, backward=b.backward, gradients=b.gradients,
            image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
            scan=self.scan, capacity=capacity, max_sort_pairs=self.max_sort_pairs,
            per_splat=self.use_persplat_backward, per_bucket=self.use_flat_bucket_backward,
            stbn_compacted=self.stbn_config.backward_compacted,
            fast_backward=self._fast_backward,
            coopmat_backward=self._coopmat_backward)
        self.regularizer = Regularizer(
            commands, kernels, primitive=b.primitive, gradients=b.gradients,
            cluster_visible=visible, config=self.regularization_config, capacity=capacity)
        self.optimizer = AdamOptimizer(
            commands, kernels, primitive=b.primitive, adam=b.adam, gradients=b.gradients,
            sh=b.sh, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height, config=self.optimizer_config,
            ema_tail=b.ema_tail, split_batch_pairs=self._split_pairs)
        self.densify_stats = DensifyStatistics(
            commands, kernels, primitive=b.primitive, resources=b.densification,
            gradients=b.gradients, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height)
        self.mip_filter = MipFilter(self.device, commands, kernels, primitive=b.primitive,
                                    resources=b.mip, capacity=capacity)
        self.opacity_reset = OpacityReset(commands, kernels, primitive=b.primitive,
                                          adam=b.adam, capacity=capacity)
        arena = ArenaCommitter(commands, kernels, b.densification.scratch_arena, capacity)
        self.morton = MortonReorder(
            commands, kernels, primitive=b.primitive, adam=b.adam, eta=b.eta, sh=b.sh,
            sort=self.sort, scan=self.scan, arena=arena, capacity=capacity,
            structure=b.structure)
        self.simple_densifier = SimpleDensifier(
            commands, kernels, primitive=b.primitive, adam=b.adam,
            resources=b.densification, eta=b.eta, sh=b.sh, scan=self.scan, arena=arena,
            width=self.width, height=self.height, capacity=capacity,
            structure=b.structure, morton=self.morton)
        if b.eta is not None:
            self.structure_densifier = StructureDensifier(
                commands, kernels, primitive=b.primitive, adam=b.adam,
                resources=b.densification, eta=b.eta, split=b.structure,
                gradients=b.gradients, raster=b.raster, sh=b.sh, scan=self.scan,
                arena=arena, opacity=self.opacity_reset, width=self.width,
                height=self.height, capacity=capacity,
                optimizer_beta2=self.optimizer_config.beta2, morton=self.morton)
        self.removal_pruner = RemovalPruner(
            commands, kernels, rasterizer=self.rasterizer, raster=b.raster,
            scores=b.densification.blend_weight, primitives=self.primitives,
            densifier=self.simple_densifier, capacity=capacity)

    @property
    def last_submit_id(self) -> int:
        return self.commands.last_submit_id

    @property
    def iteration(self) -> int:
        """Adam step count; densification uses it as a decorrelation seed."""
        return self.optimizer.step_count if self.optimizer is not None else 0

    @property
    def stbn_slices(self) -> int:
        """Temporal period of the mask; per-camera visit counters wrap at it."""
        return self.stbn.slices

    def set_active_sh_degree(self, degree: int) -> None:
        self.active_sh_degree = max(0, min(int(degree), self.appearance_config.sh_degree))

    def set_extinction_hardness(self, hardness: float) -> None:
        self.extinction_hardness = float(hardness)

    def _current_render_state(self) -> IterationContextualVariables:
        return IterationContextualVariables(hardness_value=self.extinction_hardness,
                                            sh_degree=self.active_sh_degree)

    def _stbn_kwargs(self, contextual: IterationContextualVariables | None) -> dict:
        return self.stbn.step_kwargs(contextual.contextual_stbn if contextual is not None else None)

    def load_snapshot(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, features_rest: np.ndarray | None = None,
                      natural_vignetting: float = 0.0, filter_3d: np.ndarray | None = None,
                      mip_kernel_size: float | None = None, active_sh_degree: int | None = None,
                      opacity_logits: np.ndarray | None = None, *, reset_optimizer: bool = True) -> None:
        """Replace all primitives. Offline rendering can skip resetting unused optimizer buffers."""
        self.rasterizer.natural_vignetting = natural_vignetting
        if filter_3d is not None:
            self.buffers.primitive.filter_3d.storage.copy_from_numpy(np.ascontiguousarray(filter_3d))
        if active_sh_degree is not None:
            self.set_active_sh_degree(active_sh_degree)
        self.set_gaussians(means, log_scales, rot_quats, opacities, color_logits, opacity_logits)
        if not self.viewer_only and reset_optimizer:
            self.optimizer.clear_state()
            self.optimizer.reset()
            if self.ppisp is not None:
                self.ppisp.reset()
        if self.buffers.sh_enabled:
            if (not self.viewer_only and reset_optimizer) or features_rest is None:
                self.primitives.clear_features_rest()
            self.primitives.write_features_rest(features_rest)

    def set_gaussians(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, opacity_logits: np.ndarray | None = None) -> None:
        """Upload primitives without touching optimizer state (valid on the viewer)."""
        records = gaussian_records(
            self.primitives.dtype, means=means, log_scales=log_scales,
            rot_quats=rot_quats, opacities=opacities, color_logits=color_logits)
        if opacity_logits is not None:
            records["opacity"] = opacity_logits
        self.primitives.write(records)
        if hasattr(self, "rasterizer") and self.rasterizer is not None:
            self.rasterizer.invalidate_cluster_aabbs()

    def resize(self, max_splats: int, max_sort_pairs: int | None = None) -> None:
        """Re-allocate a render-only pipeline for ``max_splats``; contents are lost."""
        assert self.viewer_only, "resizing a training pipeline would drop its state"
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only=True)
        # Release the old set first so both never coexist in VRAM.
        self.buffers = self.scan = self.sort = self.primitives = self.rasterizer = None
        self.commands.clear_dispatch_cache()
        self.buffers = buffers.allocate_viewer(
            device=self.device, shared_data_module=self.shared_data_module,
            **self._allocation_sizes())
        self._build_components()

    def on_hot_reload(self) -> None:
        """Refresh the reflection module after ``device.reload_all_programs()``."""
        self.commands.clear_dispatch_cache()
        self.shared_data_module = _module_for_reflection(self.device, self.slang_session)

    def warm_pipelines(self) -> None:
        """Create driver compute pipelines for the active training path up front."""
        selected = []
        r = self.rasterizer
        rk = r._k
        selected.extend([rk.clear_textures, rk.bucket_count,
                         rk.forward_fast if r._fast_forward else rk.forward])
        if r._lpt_enabled:
            selected.extend([rk.lpt_clear_hist, rk.lpt_hist, rk.lpt_scan_hist, rk.lpt_scatter_order])
        if self._batch_views > 1:
            selected.append(rk.prepare_batch_args)
        if r.config.cluster_cull:
            selected.extend([rk.build_cluster_aabb, rk.cull_clusters_frustum])
        if r.config.fused_binning:
            selected.extend([
                rk.clear_tile_ranges_and_counter, rk.prepare_depth_args,
                rk.bin_project_emit_sh if r._sh is not None else rk.bin_project_emit,
                rk.prepare_pair_args, rk.identify_tile_ranges_shifted,
            ])
        else:
            selected.extend([rk.clear_tile_ranges, rk.bin_count, rk.gather_tile_counts,
                             rk.identify_tile_ranges])
            if r._sh is not None:
                selected.append(rk.sh_forward)
            selected.append(rk.bin_emit_splats if r.config.bin_emit_mode == "splat" else rk.bin_emit)
        selected.extend(vars(self.scan._k).values())
        selected.extend(vars(self.sort._k).values())
        if self.viewer_only:
            self.kernels.warm_pipelines(selected)
            return
        lk = self.loss._k
        if self.loss.config.ssim_weight > 0:
            if self.loss.config.ssim_window == 3:
                selected.append(lk.ssim_pairs if self.loss.paired else lk.ssim_grad3)
            if self.loss.config.needs_ssim_maps:
                selected.extend([lk.ssim_maps, lk.ssim_grad])
        else:
            selected.append(lk.loss)
        bk = self.backward._k
        if self.backward.per_bucket:
            selected.extend([bk.tile_max_processed, bk.scatter_live_buckets, bk.bucket_prepare_dispatch])
            if self.backward.fast_backward:
                selected.extend([bk.backward_fast, bk.backward_fast_sg, bk.backward_fast_notrack])
            else:
                selected.append(bk.backward_persbucket)
        else:
            selected.append(bk.backward_persplat if self.backward.per_splat else bk.backward)
        if not self._fused_backward_adam:
            if self.backward.per_splat:
                selected.append(bk.projection_backward_aos if self.backward.fast_backward else bk.projection_backward)
            if self.buffers.sh_enabled:
                selected.append(bk.sh_backward)
        ok = self.optimizer._k
        selected.append(ok.prepare_args)
        if self._fused_backward_adam:
            selected.append(ok.fused_backward_adam_sh if self.buffers.sh_enabled else ok.fused_backward_adam)
        if self._batch_grad_accum:
            if not self._stub_batch_grads:
                selected.append(ok.accum_batch_grads_sh if self.buffers.sh_enabled else ok.accum_batch_grads)
            if self.can_defer_batch(2):
                selected.extend([ok.accum_batch_deferred_sh, ok.fused_batch_adam_sh])
            if self._batch_views > 1:
                selected.append(ok.direct_batch_adam_sh)
                if self._split_pairs:
                    selected.append(ok.defer_pair_sh)
        if (self._batch_grad_accum and not self._stub_batch_grads) or not self._fused_backward_adam:
            selected.append(ok.adam)
            if self.buffers.sh_enabled:
                selected.append(ok.adam_rest)
        if self._ema_tail:
            selected.extend([ok.ema_update, ok.ema_commit])
        # Densification / Morton / Mip kernels triggered during training iterations.
        sd = self.simple_densifier
        if sd is not None:
            selected.extend([sd._k.decide_actions, sd._k.snapshot_count, sd._k.prepare_dispatch,
                             sd._k.build_prune_mask,
                             sd._k.split_and_clone_sh if self.buffers.sh_enabled else sd._k.split_and_clone])
            selected.extend([sd._k.scatter_compact_gaussian, sd._k.scatter_compact_adam,
                             sd._k.scatter_compact_features, sd._k.scatter_compact_adam_rest])
            if self.buffers.eta is not None:
                selected.append(sd._k.scatter_compact_eta_only)
        st = self.structure_densifier
        if st is not None:
            if st._has_probes and st._probe_k is not None:
                selected.extend([st._probe_k.score_probes, st._probe_k.decide_actions_probes,
                                 st._probe_k.split_sh_probes if self.buffers.sh_enabled else st._probe_k.split_probes,
                                 st._probe_k.clear_probe_buffers])
                if hasattr(st._k, "scatter_compact_probe_slot"):
                    selected.append(st._k.scatter_compact_probe_slot)
            else:
                selected.extend([st._k.score, st._k.decide_actions,
                                 st._k.split_sh if self.buffers.sh_enabled else st._k.split])
        if self.morton is not None:
            selected.extend(vars(self.morton._k).values())
        if self.mip_filter is not None:
            selected.extend(vars(self.mip_filter._k).values())
        # Deduplicate preserving order.
        seen: set[int] = set()
        unique = [k for k in selected if not (id(k) in seen or seen.add(id(k)))]
        self.kernels.warm_pipelines(unique)

    def record_forward(self, camera: Camera, contextual: IterationContextualVariables,
                       *, camera_slot: int | None = None, views: int = 1) -> None:
        config = self.raster_config
        compact = config.compact_box_mult
        if config.compact_box_until and self.iteration >= config.compact_box_until:
            compact = 1.0
        emit_active_bits = (
            self._batch_grad_accum
            or (self._fused_backward_adam and self.optimizer_config.sparse_adam)
        )
        self.rasterizer.record(camera, contextual, compact_box_mult=compact,
                               emit_active_bits=emit_active_bits,
                               camera_slot=camera_slot, views=views)

    def record_loss(self, contextual: IterationContextualVariables, *,
                    rendered: spy.Texture | None = None) -> None:
        self.targets.flush()
        self.loss.record(rendered=self.buffers.raster.output_image if rendered is None else rendered,
                         target=self.targets.active,
                         stbn_kwargs=self._stbn_kwargs(contextual), iteration=self.iteration,
                         image_size=(self.rasterizer.width, self.rasterizer.height))

    def _record_structure_accum(self, contextual: IterationContextualVariables,
                                *, use_seed_aos: bool = False, view: int = 0, views: int = 1) -> None:
        variables = contextual.densification_variables
        if variables is not None and variables.structure_tensor_texture is not None:
            structure = variables.structure_tensor_texture
            if not isinstance(structure, spy.Texture):
                structure = self.targets.structure_texture(structure)
            kwargs = dict(variables.structure_kwargs or {})
            if kwargs.get("pass_idx") is None:
                kwargs["pass_idx"] = self.iteration
            with self.commands.marker_group("structure_accum"):
                self.structure_densifier.accumulate_scores(
                    structure, self.rasterizer.camera_for_views(views), view=view, views=views,
                    loss_gradient=self.buffers.loss.image_gradient,
                    eta_high_threshold=self.structure_config.eta_high_threshold,
                    eta_low_threshold=self.structure_config.eta_low_threshold,
                    probe_radius=self.structure_config.probe_radius,
                    use_seed_aos=use_seed_aos,
                    **kwargs)

    def record_backward(self, contextual: IterationContextualVariables) -> None:
        self.backward.record(contextual, self._stbn_kwargs(contextual))
        self._record_structure_accum(contextual)
        if self.backward.tracks_screen_gradient(contextual):
            with self.commands.marker_group("accumulate_iter"):
                self.densify_stats.accumulate((self.rasterizer.width, self.rasterizer.height))

    def train_step(self, camera: Camera, *, lrs: AdamLRs,
                   contextual: IterationContextualVariables | None = None) -> None:
        """Forward, loss, backward, regularization and Adam in one submit."""
        if contextual is None:
            contextual = self._current_render_state()
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        step = self.iteration
        ppisp = self.ppisp
        slot = ppisp.slot(contextual.ppisp_view_index, step) if ppisp is not None else None
        pixels = camera.image_size[0] * camera.image_size[1]
        if slot is not None:
            ppisp.set_image_size(*camera.image_size)
        output = self.buffers.raster.output_image
        gradient = self.buffers.loss.image_gradient
        group = self.commands.marker_group
        with self.commands.recording("train_step"):
            with group("forward"):
                self.record_forward(camera, contextual)
            with group("loss"):
                rendered = ppisp.record_forward(output, slot) if slot is not None else output
                self.record_loss(contextual, rendered=rendered)
            if self._fused_backward_adam and slot is None:
                variables = contextual.densification_variables
                with group("backward"):
                    self.backward.record_blend_only(contextual, self._stbn_kwargs(contextual))
                    self._record_structure_accum(contextual, use_seed_aos=True)
                with group("adam"):
                    self.optimizer.record_fused_backward_step(
                        lrs, contextual.sh_degree,
                        camera_buffer=self.rasterizer.camera_buffer,
                        filter_3d=self.buffers.primitive.filter_3d,
                        densification=self.buffers.densification,
                        raster_config=self.raster_config,
                        track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                        track_blend_weight=(variables is not None and variables.track_blend_weight),
                        frame_dim=camera.image_size,
                        pixels_per_step=pixels,
                        opacity_entropy_weight=contextual.opacity_entropy_weight,
                        scale_reg_decoupled=contextual.scale_reg_decoupled,
                        active_bits=self.buffers.raster.tile_count_by_depth,
                        use_active_bits=(
                            self.optimizer_config.sparse_adam
                            and self.rasterizer.last_used_fused_binning
                        ),
                    )
            else:
                with group("backward"):
                    if slot is not None:
                        ppisp.record_backward(output, gradient, slot)
                    self.record_backward(contextual)
                with group("regularization"):
                    self.regularizer.record(scale=pixels / (self.width * self.height))
                with group("adam"):
                    self.optimizer.record(lrs, contextual.sh_degree, pixels_per_step=pixels,
                                          opacity_entropy_weight=contextual.opacity_entropy_weight,
                                          scale_reg_decoupled=contextual.scale_reg_decoupled)
                    if slot is not None:
                        ppisp.record_step(slot, step, update=lrs.color != 0.0)

    def can_defer_batch(self, views: int) -> bool:
        return (2 <= views <= 4 and self._batch_grad_accum and self._fused_backward_adam
                and not self._ppisp_views and self.buffers.sh is not None
                and self.buffers.sh.features_rest_grad.shape[0] >= self.max_splats * 21)

    def _can_batch_raster(self, views: list[tuple[Camera, IterationContextualVariables, spy.Texture]]) -> bool:
        split = self._split_pairs and len(views) == 4
        if not split and len(views) > self._batch_views:
            return False
        cutoff = self.loss_config.ssim_window_until
        if cutoff and self.iteration >= cutoff:
            return False
        first, ctx, _ = views[0]
        width, height = first.image_size
        tracking = ctx.densification_variables
        track_blend = tracking is not None and tracking.track_blend_weight
        for cam, current, target in views:
            if (cam.image_size != first.image_size or current.hardness_value != 1.0
                    or current.sh_degree != ctx.sh_degree
                    or self.backward.tracks_screen_gradient(current) != self.backward.tracks_screen_gradient(ctx)
                    or (current.contextual_stbn is not None
                        and 0 < current.contextual_stbn.pixels_per_tile < TILE_AREA)
                    or not isinstance(target, spy.Texture) or target.format != spy.Format.rgba8_unorm
                    or target.width < width or target.height < height
                    or not target.desc.usage & spy.TextureUsage.copy_source):
                return False
            props = current.densification_variables
            if (props is not None and props.structure_tensor_texture is not None
                    and not isinstance(props.structure_tensor_texture, spy.Texture)):
                return False
            if (props is not None and props.track_blend_weight) != track_blend:
                return False
        return True

    def _record_batched_raster(self, views, prev_cam_centers, lrs, total_pixels) -> None:
        if self._split_pairs and len(views) == 4:
            self._record_raster_group(views[:2], prev_cam_centers[:1], lrs, total_pixels, defer_pair=True)
            self._record_raster_group(views[2:], prev_cam_centers, lrs, total_pixels, camera_base=2)
        else:
            self._record_raster_group(views, prev_cam_centers, lrs, total_pixels)

    def _record_raster_group(self, views, prev_cam_centers, lrs, total_pixels, *,
                             camera_base: int = 0, defer_pair: bool = False) -> None:
        count = len(views)
        cam, ctx, _ = views[-1]
        self.set_extinction_hardness(ctx.hardness_value)
        self.set_active_sh_degree(ctx.sh_degree)
        b = self.buffers
        props = ctx.densification_variables
        self.targets.record_batch([v[2] for v in views], b.loss.batch_target, *cam.image_size)
        group = self.commands.marker_group
        with group("forward"):
            self.record_forward(cam, ctx, camera_slot=camera_base + count - 1, views=count)
        with group("loss"):
            self.loss.record(rendered=b.raster.output_image, target=b.loss.batch_target,
                             stbn_kwargs=self._stbn_kwargs(ctx), iteration=self.iteration,
                             image_size=cam.image_size, views=count)
        with group("backward"):
            self.backward.record_blend_only(ctx, self._stbn_kwargs(ctx), views=count)
            # Scores share per-splat counters and probe cells. Keep view order
            # and finish all reads before Adam consumes the seed slices.
            for index, (_, context, _) in enumerate(views):
                self._record_structure_accum(context, use_seed_aos=True, view=index, views=count)
        with (contextlib.nullcontext() if defer_pair else group("adam")):
            self.optimizer.record_fused_batch_step(
                lrs, ctx.sh_degree, prev_cam_centers=prev_cam_centers,
                camera_buffer=self.rasterizer.camera_for_views(count),
                filter_3d=b.primitive.filter_3d, densification=b.densification,
                raster_config=self.raster_config, track_screen_grad=self.backward.tracks_screen_gradient(ctx),
                track_blend_weight=props is not None and props.track_blend_weight,
                frame_dim=cam.image_size, pixels_per_step=total_pixels,
                opacity_entropy_weight=ctx.opacity_entropy_weight, scale_reg_decoupled=ctx.scale_reg_decoupled,
                active_bits=b.raster.tile_count_by_depth, use_active_bits=True,
                direct_seeds=True, defer_pair=defer_pair)

    def train_step_batch(
        self, views: list[tuple[Camera, IterationContextualVariables, spy.Texture]],
        *, lrs: AdamLRs, total_pixels: float,
    ) -> None:
        """Record 2..4 GPU-resident views of a batch into a single command buffer/submit."""
        n = len(views)
        if not self.can_defer_batch(n):
            raise ValueError("Single-submit batching requires 2..4 views and full deferred SH scratch")
        if self._stub_batch_grads and not all(isinstance(v[2], spy.Texture) for v in views):
            raise ValueError("Gradient stubs require resident batch targets")
        cams = [v[0] for v in views]
        self.rasterizer.upload_camera_batch(cams)
        prev_cam_centers: list[list[float]] = []
        for cam in cams[:-1]:
            vm = cam.view_matrix
            cc = -(vm[:3, :3].T @ vm[:3, 3])
            prev_cam_centers.append([float(cc[0]), float(cc[1]), float(cc[2]), 0.0])
        group = self.commands.marker_group
        with self.commands.recording("train_step_batch"):
            if self._can_batch_raster(views):
                self._record_batched_raster(views, prev_cam_centers, lrs, total_pixels)
                return
            for vi, (cam, ctx_v, tgt) in enumerate(views):
                self.set_extinction_hardness(ctx_v.hardness_value)
                self.set_active_sh_degree(ctx_v.sh_degree)
                self.targets.select(tgt)
                variables = ctx_v.densification_variables
                with group("forward"):
                    self.record_forward(cam, ctx_v, camera_slot=vi)
                with group("loss"):
                    self.record_loss(ctx_v, rendered=self.buffers.raster.output_image)
                with group("backward"):
                    self.backward.record_blend_only(ctx_v, self._stbn_kwargs(ctx_v))
                    self._record_structure_accum(ctx_v, use_seed_aos=True)
                if vi < n - 1:
                    self.optimizer.accum_batch_deferred_sh(
                        view_idx=vi,
                        first_view=(vi == 0),
                        camera_buffer=self.rasterizer.camera_buffer,
                        filter_3d=self.buffers.primitive.filter_3d,
                        densification=self.buffers.densification,
                        raster_config=self.raster_config,
                        track_screen_grad=self.backward.tracks_screen_gradient(ctx_v),
                        track_blend_weight=(variables is not None and variables.track_blend_weight),
                        frame_dim=cam.image_size,
                        active_bits=self.buffers.raster.tile_count_by_depth,
                        use_active_bits=self.rasterizer.last_used_fused_binning,
                    )
                else:
                    with group("adam"):
                        self.optimizer.record_fused_batch_step(
                            lrs, ctx_v.sh_degree,
                            prev_cam_centers=prev_cam_centers,
                            camera_buffer=self.rasterizer.camera_buffer,
                            filter_3d=self.buffers.primitive.filter_3d,
                            densification=self.buffers.densification,
                            raster_config=self.raster_config,
                            track_screen_grad=self.backward.tracks_screen_gradient(ctx_v),
                            track_blend_weight=(variables is not None and variables.track_blend_weight),
                            frame_dim=cam.image_size,
                            pixels_per_step=total_pixels,
                            opacity_entropy_weight=ctx_v.opacity_entropy_weight,
                            scale_reg_decoupled=ctx_v.scale_reg_decoupled,
                            active_bits=self.buffers.raster.tile_count_by_depth,
                            use_active_bits=self.rasterizer.last_used_fused_binning,
                        )

    def train_step_batch_view(
        self, camera: Camera, *, lrs: AdamLRs,
        contextual: IterationContextualVariables,
        first_view: bool, last_view: bool, total_pixels: float,
        view_idx: int = 0,
        prev_cam_centers: list[list[float]] | None = None,
    ) -> None:
        """One view of a multi-view batch: accumulate grads, run Adam on last_view."""
        if self._stub_batch_grads:
            raise RuntimeError("Gradient stubs require train_step_batch for every multi-view step")
        assert self._batch_grad_accum and self._fast_backward and self._all_visible is not None
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        variables = contextual.densification_variables
        group = self.commands.marker_group
        use_deferred = (
            self._fused_backward_adam
            and prev_cam_centers is not None
            and len(prev_cam_centers) <= 3
            and self.buffers.sh is not None
            and self.buffers.sh.features_rest_grad.shape[0] >= self.max_splats * 21
            and (not last_view or len(prev_cam_centers) >= 1)
        )
        with self.commands.recording("train_step_batch_view"):
            with group("forward"):
                self.record_forward(camera, contextual)
            with group("loss"):
                self.record_loss(contextual, rendered=self.buffers.raster.output_image)
            with group("backward"):
                self.backward.record_blend_only(contextual, self._stbn_kwargs(contextual))
                self._record_structure_accum(contextual, use_seed_aos=True)
            if use_deferred:
                if not last_view:
                    self.optimizer.accum_batch_deferred_sh(
                        view_idx=view_idx,
                        first_view=first_view,
                        camera_buffer=self.rasterizer.camera_buffer,
                        filter_3d=self.buffers.primitive.filter_3d,
                        densification=self.buffers.densification,
                        raster_config=self.raster_config,
                        track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                        track_blend_weight=(variables is not None and variables.track_blend_weight),
                        frame_dim=camera.image_size,
                        active_bits=self.buffers.raster.tile_count_by_depth,
                        use_active_bits=self.rasterizer.last_used_fused_binning,
                    )
                else:
                    with group("adam"):
                        self.optimizer.record_fused_batch_step(
                            lrs, contextual.sh_degree,
                            prev_cam_centers=prev_cam_centers,
                            camera_buffer=self.rasterizer.camera_buffer,
                            filter_3d=self.buffers.primitive.filter_3d,
                            densification=self.buffers.densification,
                            raster_config=self.raster_config,
                            track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                            track_blend_weight=(variables is not None and variables.track_blend_weight),
                            frame_dim=camera.image_size,
                            pixels_per_step=total_pixels,
                            opacity_entropy_weight=contextual.opacity_entropy_weight,
                            scale_reg_decoupled=contextual.scale_reg_decoupled,
                            active_bits=self.buffers.raster.tile_count_by_depth,
                            use_active_bits=self.rasterizer.last_used_fused_binning,
                        )
            else:
                self.optimizer.accum_batch_view(
                    contextual.sh_degree,
                    camera_buffer=self.rasterizer.camera_buffer,
                    filter_3d=self.buffers.primitive.filter_3d,
                    densification=self.buffers.densification,
                    raster_config=self.raster_config,
                    track_screen_grad=self.backward.tracks_screen_gradient(contextual),
                    track_blend_weight=(variables is not None and variables.track_blend_weight),
                    frame_dim=camera.image_size,
                    first_view=first_view,
                    active_bits=self.buffers.raster.tile_count_by_depth,
                    use_active_bits=self.rasterizer.last_used_fused_binning,
                )
                if last_view:
                    with group("adam"):
                        self.optimizer.record(
                            lrs, contextual.sh_degree,
                            pixels_per_step=total_pixels,
                            opacity_entropy_weight=contextual.opacity_entropy_weight,
                            scale_reg_decoupled=contextual.scale_reg_decoupled,
                            cluster_visible_override=self._all_visible,
                        )

    def rasterize(self, camera: Camera,
                  contextual: IterationContextualVariables | None = None) -> None:
        if contextual is None:
            contextual = self._current_render_state()
        self.rasterizer.record(camera, contextual)

    def render(self, camera: Camera) -> None:
        with self.commands.recording("render"):
            self.rasterize(camera)
        self.runtime.wait_for_idle()

    def read_output_image(self) -> np.ndarray:
        with self.gpu_lock:
            return self.buffers.raster.output_image.to_numpy()[:self.rasterizer.height, :self.rasterizer.width]

    def read_bin_debug(self) -> tuple[np.ndarray, np.ndarray, int, int]:
        r = self.buffers.raster
        with self.gpu_lock:
            starts = r.tile_start.to_numpy().view(np.uint32)
            ends = r.tile_end.to_numpy().view(np.uint32)
            overlap = r.gaussian_count_per_pixel.to_numpy().view(np.uint32)
        n = self.rasterizer.num_tiles
        start = (self.rasterizer.last_views - 1) * n
        tiles = slice(start, start + n)
        tile_counts = np.clip(ends[tiles].astype(np.int64) - starts[tiles].astype(np.int64),
                              0, None).astype(np.uint32)
        return (tile_counts, overlap.reshape(-1, self.width)[:self.rasterizer.height, :self.rasterizer.width],
                self.rasterizer.num_tiles_x, self.rasterizer.num_tiles_y)
