# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Which camera, and which STBN mask slice and budget, each training step uses."""

from __future__ import annotations

import random

import numpy as np

from trainer.backend.render.stbn_table import pixels_per_tile
from trainer.config.config import StbnConfig, StbnVariables
from trainer.frontend.schedule import StbnDensitySchedule


class CameraSampler:
    """``ours``: uniform draws with replacement. ``sadgs``: SADGS's shuffled epochs."""

    def __init__(self, mode: str, train_indices, test_indices, seed: int,
                 rng: np.random.Generator) -> None:
        self.mode = mode
        self._rng = rng
        self._train_arr = np.asarray(train_indices, dtype=np.int64)
        if mode == "sadgs":
            self._py = random.Random(seed)
            train = list(train_indices)
            test = list(test_indices)
            # SADGS shuffles both splits at scene load; the test shuffle consumes the stream too.
            self._py.shuffle(train)
            self._py.shuffle(test)
            self._base = list(train)
            self._stack = list(self._base)
            print(f"[sample-mode=sadgs] replicating SADGS random-shuffle sampling "
                  f"(seed={seed}, {len(self._base)} train cams, batch_size=1, "
                  f"first epoch in load-shuffled order, reshuffle on refill)")

    def next(self) -> int:
        """The train-camera index to optimize this iteration."""
        if self.mode == "sadgs":
            if not self._stack:
                self._stack.extend(self._base)
                self._py.shuffle(self._stack)
            return self._stack.pop(0)
        return int(self._train_arr[self._rng.integers(0, self._train_arr.shape[0])])


class StbnSampler:
    """The mask slice and per-tile budget of each sparse step.
    Slices follow each camera's visit count plus a per-camera phase, so cameras don't march in
    lockstep; ``independent`` draws random slices from its own RNG (the temporal ablation)."""

    def __init__(self, config: StbnConfig, slices: int) -> None:
        self.density = StbnDensitySchedule(target_fraction=config.pixel_fraction,
                                           warmup=config.warmup_iters)
        self.slices = max(int(slices), 1)
        self.seed = int(config.seed)
        self.independent = config.independent
        self.visits: dict[int, int] = {}
        self.phases: dict[int, int] = {}
        self._rng = np.random.default_rng(self.seed)

    def variables(self, camera_index: int, step: int) -> StbnVariables:
        budget = pixels_per_tile(self.density.at(step))
        if self.independent:
            return StbnVariables(slice_index=int(self._rng.integers(self.slices)),
                                 pixels_per_tile=budget)
        if camera_index not in self.phases:
            mixed = int(camera_index) * 2654435761 + self.seed * 40503
            self.phases[camera_index] = mixed % self.slices
        visit = self.visits.get(camera_index, 0)
        self.visits[camera_index] = visit + 1
        return StbnVariables(slice_index=(visit + self.phases[camera_index]) % self.slices,
                             pixels_per_tile=budget)


def group_fisheye_training_views(images, train_indices) -> list[tuple[int, ...]]:
    """Group masked virtual fisheye faces by source image; keep other cameras independent.

    Only indices in the training split are returned. A partially held-out fisheye
    would silently change the batch objective, so it is rejected.
    """
    from collections import defaultdict

    all_faces = defaultdict(list)
    selected = set(train_indices)
    for index, entry in enumerate(images):
        remap = getattr(entry, "remap", None)
        if entry.source_name is not None and remap is not None and remap.valid_mask is not None:
            all_faces[entry.source_name].append(index)

    groups = []
    seen = set()
    for index in train_indices:
        entry = images[index]
        name = getattr(entry, "source_name", None)
        if name in all_faces and index in all_faces[name]:
            if name in seen:
                continue
            faces = all_faces[name]
            if not all(i in selected for i in faces):
                raise ValueError(f"fisheye source {name!r} is split between train and held-out faces")
            seen.add(name)
            groups.append(tuple(faces))
        else:
            groups.append((index,))
    return groups


class FisheyeGroupSampler:
    """Sample source images uniformly, returning all their training faces."""

    def __init__(self, mode, images, train_indices, seed, rng):
        self.groups = group_fisheye_training_views(images, train_indices)
        if not self.groups:
            raise ValueError("cannot sample fisheye groups without training views")
        self._sampler = CameraSampler(mode, range(len(self.groups)), (), seed, rng)

    def next(self) -> tuple[int, ...]:
        return self.groups[self._sampler.next()]
