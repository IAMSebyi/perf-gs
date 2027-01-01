# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Reference 3DGS densification: gradient-driven clone/split, then prune and compact."""

from __future__ import annotations

from trainer.backend.densify.densifier import Densifier


class SimpleDensifier(Densifier):
    """One wait-free tick: decide, split/clone into the tail, prune, compact in place."""

    KERNELS = {
        "decide_actions": ("densify/decide_actions_simple.slang", "decideActionsSimple"),
        "split_and_clone": ("densify/split_and_clone.slang", "splitAndClone"),
        "split_and_clone_sh": ("densify/split_and_clone.slang", "splitAndCloneSH"),
    }

    def record(
        self,
        cfg,
        grad_thresh: float = 0.0002,
        scale_thresh: float | None = None,
        prune_big_scale: float | None = None,
        allow_scale_prune: bool = True,
        carry_eta: bool = False,
        min_blend_weight: float = 0.0,
        morton_bounds=None,
    ) -> None:
        if carry_eta and self._eta is None:
            raise RuntimeError("carry_eta requires EtaResources")
        if scale_thresh is None:
            scale_thresh = cfg.t_big_scale * 0.1
        grad_thresh_internal = self._grad_threshold_internal(grad_thresh)
        big_scale = prune_big_scale if prune_big_scale is not None else cfg.t_big_scale
        primitive, adam, r = self._primitive, self._adam, self._resources
        k, capacity = self._k, self._capacity

        with self._marker_group("densify_simple"):
            self._dispatch(k.decide_actions, "decide_actions_simple",
                thread_count=[capacity, 1, 1],
                gaussians=primitive.values.storage,
                num_gaussians_counter=primitive.active_count.storage,
                grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
                visibility_count_accum=r.visibility_count.storage,
                blend_weight_accum=r.blend_weight.storage,
                action=r.actions.storage,
                grad_thresh=grad_thresh_internal,
                scale_thresh=scale_thresh,
                t_opacity=cfg.t_opacity,
                t_big_scale=big_scale,
                allow_scale_prune=1 if allow_scale_prune else 0,
                min_blend_weight=float(min_blend_weight),
                max_splats=capacity)
            self._snapshot_count(primitive.active_count, r.pre_count)
            self._prepare_dispatch(r.pre_count)
            split_kwargs = dict(
                gaussians=primitive.values.storage,
                adam_state=adam.state.storage,
                num_gaussians_counter=primitive.active_count.storage,
                action=r.actions.storage,
                pre_count_buf=r.pre_count.storage,
                max_splats=capacity)
            if self._sh is not None:
                split_kwargs.update(
                    features_rest=self._sh.features_rest.storage,
                    adam_rest=self._sh.adam_rest.storage,
                    rest_floats=self._sh.rest_floats)
            self._dispatch_indirect(
                k.split_and_clone_sh if self._sh is not None else k.split_and_clone,
                "split_and_clone", r.dispatch_args, **split_kwargs)
            self._snapshot_count(primitive.active_count, r.post_count)
            self._build_prune_mask()
            self._compact_or_morton(carry_eta=carry_eta, morton_bounds=morton_bounds)

    def run(
        self,
        cfg,
        grad_thresh: float = 0.0002,
        scale_thresh: float | None = None,
        prune_big_scale: float | None = None,
        allow_scale_prune: bool = True,
        carry_eta: bool = False,
        min_blend_weight: float = 0.0,
        morton_bounds=None,
    ) -> dict:
        with self._commands.recording("densify_simple"):
            self.record(
                cfg,
                grad_thresh=grad_thresh,
                scale_thresh=scale_thresh,
                prune_big_scale=prune_big_scale,
                allow_scale_prune=allow_scale_prune,
                carry_eta=carry_eta,
                min_blend_weight=min_blend_weight,
                morton_bounds=morton_bounds,
            )
        return {"pre_count": None, "post_split_count": None, "final_count": None}
