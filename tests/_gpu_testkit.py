# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Session-scoped GPU device and Slang session pool for tests.

Reusing one device per backend across the pytest session avoids hundreds of
repeated Vulkan/D3D12 device creations and shader recompilations, keeping the
GPU suite fast and stable within a single process.
"""

from __future__ import annotations

import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device, create_slang_session
from trainer.backend.compute.kernels import KernelLibrary

BACKENDS = ("vulkan", "d3d12")

_devices: dict[str, spy.Device] = {}
_errors: dict[str, str] = {}
_sessions: dict[tuple[int, tuple[tuple[str, str], ...]], spy.SlangSession] = {}
_kernels: dict[tuple[int, int, str, str], spy.ComputeKernel] = {}
_orig_kernel_method = None
_required_backends: frozenset[str] = frozenset()


def configure_required_backends(raw: str) -> None:
    """Record backends that must fail (not skip) if device creation fails."""
    global _required_backends
    names = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = sorted(set(names) - set(BACKENDS))
    if unknown:
        raise pytest.UsageError(
            f"Unknown --require-backends value(s): {', '.join(unknown)}. "
            f"Expected a comma-separated subset of: {', '.join(BACKENDS)}."
        )
    _required_backends = frozenset(names)


def require_or_skip_backend(backend: str, exc: BaseException) -> None:
    """Fail if ``backend`` was explicitly required via CLI, otherwise skip."""
    message = f"backend {backend!r} unavailable: {exc}"
    if backend in _required_backends:
        pytest.fail(f"Required GPU {message}")
    pytest.skip(message)


def get_gpu_device(backend: str) -> spy.Device:
    """Return the session-scoped default ``spy.Device`` for ``backend``."""
    if backend in _devices:
        return _devices[backend]
    if backend in _errors:
        require_or_skip_backend(backend, RuntimeError(_errors[backend]))
    try:
        device = create_device(backend=backend)
    except Exception as exc:  # noqa: BLE001
        _errors[backend] = str(exc)
        require_or_skip_backend(backend, exc)
    _devices[backend] = device
    return device


def get_slang_session(
    device: spy.Device,
    defines: dict[str, str] | None,
) -> spy.SlangSession:
    """Return a cached Slang session on ``device`` for the given shader defines."""
    if not defines:
        return device.slang_session
    key = (id(device), tuple(sorted((str(k), str(v)) for k, v in defines.items())))
    session = _sessions.get(key)
    if session is None:
        session = create_slang_session(device, defines)
        _sessions[key] = session
    return session


def pooled_devices() -> frozenset[spy.Device]:
    return frozenset(_devices.values())


def install_kernel_cache() -> None:
    """Reuse compiled ``ComputeKernel`` objects across tests on pooled devices."""
    global _orig_kernel_method
    if _orig_kernel_method is not None:
        return
    orig = KernelLibrary.kernel
    _orig_kernel_method = orig

    def cached_kernel(self: KernelLibrary, path: str, entry: str) -> spy.ComputeKernel:
        if self.device not in _devices.values():
            return orig(self, path, entry)
        key = (id(self.device), id(self.session), path, entry)
        kernel = _kernels.get(key)
        if kernel is None:
            kernel = orig(self, path, entry)
            _kernels[key] = kernel
        self._kernels[(path, entry)] = kernel
        return kernel

    KernelLibrary.kernel = cached_kernel  # type: ignore[method-assign]


def close_pooled_devices() -> None:
    global _orig_kernel_method
    if _orig_kernel_method is not None:
        KernelLibrary.kernel = _orig_kernel_method  # type: ignore[method-assign]
        _orig_kernel_method = None
    _kernels.clear()
    _sessions.clear()
    _errors.clear()
    for device in list(_devices.values()):
        try:
            device.close()
        except Exception:  # noqa: BLE001
            pass
    _devices.clear()
