# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Base class for compute passes that declare Slang kernels and record dispatches."""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary, KernelSpecs


class ComputePass:
    """Shared kernel-loading and command-recording plumbing for compute passes.

    Subclasses declare ``KERNELS`` (base shader entry points; inherited dicts merge
    automatically along the MRO) and may pass conditional kernel groups (e.g. SH,
    culling, variant shaders) via ``extra_kernels``.
    """

    KERNELS: ClassVar[KernelSpecs] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        merged: dict[str, tuple[str, str]] = {}
        for base in reversed(cls.__mro__):
            if issubclass(base, ComputePass) and "KERNELS" in base.__dict__:
                merged.update(base.__dict__["KERNELS"])
        cls.KERNELS = merged

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        extra_kernels: Iterable[KernelSpecs] = (),
    ) -> None:
        self._commands = commands
        specs: dict[str, tuple[str, str]] = dict(self.KERNELS)
        for group in extra_kernels:
            specs.update(group)
        self._k = kernels.load(specs)

    @property
    def commands(self) -> CommandRecorder:
        return self._commands

    def _dispatch(self, kernel, marker: str, **kwargs) -> None:
        self._commands.dispatch(kernel, marker, **kwargs)

    def _dispatch_indirect(
        self, kernel, marker: str, args_buf: spy.NDBuffer, offset: int = 0, **kwargs
    ) -> None:
        self._commands.dispatch_indirect(kernel, marker, args_buf, offset=offset, **kwargs)

    def _marker_group(self, label: str):
        return self._commands.marker_group(label)
