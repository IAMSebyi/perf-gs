# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU runtime (queue + submission) and command recording: each recorded batch
becomes one command buffer submitted under the shared queue lock."""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import slangpy as spy


@lru_cache(maxsize=None)
def marker_color(name: str) -> spy.math.float3:
    """Run-stable RGB for a debug-marker name (blake2s: builtin hash() is salted per process)."""
    digest = hashlib.blake2s(name.encode("utf-8"), digest_size=3).digest()
    # Bias into [0.35, 1.0] so colors stay legible (never near-black).
    return spy.math.float3(*(0.35 + (b / 255.0) * 0.65 for b in digest))


_MISSING = object()


class _CachedDispatch:
    """Cached root shader object, thread-group size, and per-field cursors for one kernel."""

    __slots__ = ("kernel", "pipeline", "root", "root_cursor", "ep_cursor",
                 "tgs", "fields", "last_values")

    def __init__(self, device: spy.Device, kernel) -> None:
        self.kernel = kernel
        self.pipeline = kernel.pipeline
        self.root = device.create_root_shader_object(kernel.program)
        self.root_cursor = spy.ShaderCursor(self.root)
        self.ep_cursor = self.root_cursor.find_entry_point(0)
        tgs = kernel.program.layout.entry_points[0].compute_thread_group_size
        self.tgs = (int(tgs[0]), int(tgs[1]), int(tgs[2]))
        self.fields: dict[str, spy.ShaderCursor] = {}
        self.last_values: dict[str, object] = {}

    def apply(self, kwargs: dict[str, object]) -> None:
        fields = self.fields
        last = self.last_values
        for name, value in kwargs.items():
            prev = last.get(name, _MISSING)
            if prev is not _MISSING:
                if value is prev and not isinstance(value, (dict, list)):
                    continue
                if type(value) is type(prev) and isinstance(value, (int, float, bool)) and value == prev:
                    continue
            field = fields.get(name)
            if field is None:
                field = self.ep_cursor.find_field(name)
                if not field.is_valid():
                    field = self.root_cursor.find_field(name)
                fields[name] = field
            field.write(value)
            last[name] = value


@dataclass(frozen=True)
class SubmitHandle:
    """A submitted command buffer; wait on it to bound queue depth without a full device idle."""
    submit_id: int


class CommandBatch:
    """One command buffer's worth of recorded GPU work (wraps a ``spy.CommandEncoder``)."""

    def __init__(self, encoder: spy.CommandEncoder, label: str = "", *,
                 device: spy.Device | None = None,
                 dispatch_cache: dict[int, _CachedDispatch] | None = None) -> None:
        self._encoder = encoder
        self._label = label
        self._device = device
        self._dispatch_cache = dispatch_cache
        self._pass_enc: spy.ComputePassEncoder | None = None
        self._active_groups: list[str] = []

    @property
    def encoder(self) -> spy.CommandEncoder:
        return self._encoder

    def _ensure_pass(self) -> spy.ComputePassEncoder:
        if self._pass_enc is None:
            pass_enc = self._encoder.begin_compute_pass()
            for label in self._active_groups:
                pass_enc.push_debug_group(label, marker_color(label))
            self._pass_enc = pass_enc
        return self._pass_enc

    def end_compute_pass(self) -> None:
        if self._pass_enc is not None:
            for _ in self._active_groups:
                self._pass_enc.pop_debug_group()
            self._pass_enc.end()
            self._pass_enc = None

    def _cached_entry(self, kernel) -> _CachedDispatch | None:
        if self._dispatch_cache is None or self._device is None:
            return None
        key = id(kernel)
        entry = self._dispatch_cache.get(key)
        if entry is None:
            entry = _CachedDispatch(self._device, kernel)
            self._dispatch_cache[key] = entry
        return entry

    def dispatch(self, kernel, marker: str, **kwargs) -> None:
        entry = self._cached_entry(kernel)
        thread_count = kwargs.get("thread_count")
        if entry is None or thread_count is None:
            self.end_compute_pass()
            self._encoder.insert_debug_marker(marker, marker_color(marker))
            kernel.dispatch(command_encoder=self._encoder, **kwargs)
            return
        kwargs.pop("thread_count")
        nx, ny, nz = int(thread_count[0]), int(thread_count[1]), int(thread_count[2])
        if nx <= 0 or ny <= 0 or nz <= 0:
            return
        tx, ty, tz = entry.tgs
        entry.apply(kwargs)
        pass_enc = self._ensure_pass()
        pass_enc.insert_debug_marker(marker, marker_color(marker))
        pass_enc.bind_pipeline(entry.pipeline, entry.root)
        pass_enc.dispatch_compute(spy.math.uint3(
            (nx + tx - 1) // tx, (ny + ty - 1) // ty, (nz + tz - 1) // tz))

    def dispatch_indirect(self, kernel, marker: str, args_buf: spy.NDBuffer,
                          offset: int = 0, **kwargs) -> None:
        """Record an indirect dispatch; groups_x/y/z are uint32s at ``offset`` in ``args_buf``.

        No barrier before the fetch: sgl's resource tracking covers the ``args_buf`` write.
        """
        entry = self._cached_entry(kernel)
        if entry is None:
            self.end_compute_pass()
            self._encoder.insert_debug_marker(marker, marker_color(marker))
            pass_enc = self._encoder.begin_compute_pass()
            try:
                shader_obj = pass_enc.bind_pipeline(kernel.pipeline)
                cursor = spy.ShaderCursor(shader_obj).find_entry_point(0)
                cursor.write(kwargs)
                pass_enc.dispatch_compute_indirect(spy.BufferOffsetPair(args_buf.storage, offset))
            finally:
                pass_enc.end()
            return
        entry.apply(kwargs)
        pass_enc = self._ensure_pass()
        pass_enc.insert_debug_marker(marker, marker_color(marker))
        pass_enc.bind_pipeline(entry.pipeline, entry.root)
        pass_enc.dispatch_compute_indirect(spy.BufferOffsetPair(args_buf.storage, offset))

    @contextlib.contextmanager
    def marker_group(self, label: str):
        self._active_groups.append(label)
        if self._pass_enc is not None:
            self._pass_enc.push_debug_group(label, marker_color(label))
        try:
            yield
        finally:
            self._active_groups.pop()
            if self._pass_enc is not None:
                self._pass_enc.pop_debug_group()

    def finish(self):
        self.end_compute_pass()
        return self._encoder.finish()


class GpuRuntime:
    """Owns the device and hands out CommandBatches; submissions serialize under ``gpu_lock``.

    The lock (shared with the viewer; a no-op by default) covers submits and ``wait_for_idle``,
    not single-submission fence waits or the viewer's ``present``.
    """

    def __init__(self, device: spy.Device,
                 gpu_lock: "contextlib.AbstractContextManager | None" = None) -> None:
        self.device = device
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()

    def command_batch(self, label: str, *,
                      dispatch_cache: dict[int, _CachedDispatch] | None = None) -> CommandBatch:
        return CommandBatch(
            self.device.create_command_encoder(), label,
            device=self.device, dispatch_cache=dispatch_cache)

    def submit(self, batch: CommandBatch,
               after_submit: Callable[[], None] | None = None) -> SubmitHandle:
        """Submit under the queue lock; ``after_submit`` (viewer present, serialized by sgl)
        runs after unlocking, so a stalled present cannot hold the queue against the trainer.
        """
        cmd = batch.finish()
        with self.gpu_lock:
            submit_id = self.device.submit_command_buffer(cmd)
        if after_submit is not None:
            after_submit()
        return SubmitHandle(submit_id)

    def wait_for_submit(self, handle: SubmitHandle | int) -> None:
        """Wait for one submission's fence; not under ``gpu_lock``, which would serialize
        the viewer and the trainer for the whole GPU wait.
        """
        submit_id = handle.submit_id if isinstance(handle, SubmitHandle) else handle
        self.device.wait_for_submit(submit_id)

    def wait_for_idle(self) -> None:
        """Queue-wide idle wait; a queue operation, so it takes the lock."""
        with self.gpu_lock:
            self.device.wait_for_idle()

    def queue_scope(self):
        """Lock scope for compound queue-adjacent operations (reload/reconfigure)."""
        return self.gpu_lock


class RecordingTransaction:
    """A recorded batch plus host-state commits that run once its submit succeeds."""

    def __init__(self, batch: CommandBatch) -> None:
        self.batch = batch
        self._commits: list[Callable[[], None]] = []

    def after_submit(self, commit: Callable[[], None]) -> None:
        self._commits.append(commit)

    def commit(self) -> None:
        for commit in self._commits:
            commit()


class CommandRecorder:
    """Records GPU work into the active batch, or submits each dispatch on its own.

    Shared by every GPU component, so a training step is one command buffer; ``timer``
    (a ``StepTimer``) is set only while profiling and timestamps every marker group.
    """

    def __init__(self, runtime: GpuRuntime) -> None:
        self.runtime = runtime
        self.batch: CommandBatch | None = None
        self._transaction: RecordingTransaction | None = None
        self.timer = None
        self.last_submit_id = 0
        self._dispatch_cache: dict[int, _CachedDispatch] = {}

    def clear_dispatch_cache(self) -> None:
        """Drop cached root shader objects (call on hot-reload or buffer reallocation)."""
        self._dispatch_cache.clear()

    def after_submit(self, commit: Callable[[], None]) -> None:
        """Run ``commit`` once the active recording submits (or immediately if unbatched)."""
        if self._transaction is not None:
            self._transaction.after_submit(commit)
        else:
            commit()

    def dispatch(self, kernel, marker: str, **kwargs) -> None:
        if self.batch is not None:
            self.batch.dispatch(kernel, marker, **kwargs)
            return
        transient = self.runtime.command_batch(marker)
        transient.dispatch(kernel, marker, **kwargs)
        self.last_submit_id = self.runtime.submit(transient).submit_id

    def dispatch_indirect(self, kernel, marker: str, args_buf: spy.NDBuffer,
                          offset: int = 0, **kwargs) -> None:
        if self.batch is not None:
            self.batch.dispatch_indirect(kernel, marker, args_buf, offset, **kwargs)
            return
        transient = self.runtime.command_batch(marker)
        transient.dispatch_indirect(kernel, marker, args_buf, offset, **kwargs)
        self.last_submit_id = self.runtime.submit(transient).submit_id

    @contextlib.contextmanager
    def marker_group(self, label: str):
        if self.batch is None:
            yield
            return
        batch, timer = self.batch, self.timer
        if timer is not None:
            batch.end_compute_pass()
        interval = timer.open(label, batch.encoder) if timer is not None else -1
        with batch.marker_group(label):
            try:
                yield
            finally:
                if timer is not None:
                    batch.end_compute_pass()
                    timer.close(interval, batch.encoder)

    @contextlib.contextmanager
    def recording(self, label: str):
        """Record into a fresh batch and submit it once, only if the body succeeds."""
        batch = self.runtime.command_batch(label, dispatch_cache=self._dispatch_cache)
        transaction = RecordingTransaction(batch)
        self.batch = batch
        self._transaction = transaction
        try:
            yield transaction
            self.last_submit_id = self.runtime.submit(batch).submit_id
            transaction.commit()
        finally:
            self.batch = None
            self._transaction = None

    @contextlib.contextmanager
    def attached(self, batch: CommandBatch):
        """Record into a batch the caller owns and submits (the viewer frame)."""
        previous, previous_tx = self.batch, self._transaction
        self.batch, self._transaction = batch, None
        try:
            yield
        finally:
            self.batch, self._transaction = previous, previous_tx

    def upload_texture(self, texture: spy.Texture, pixels) -> None:
        if self.batch is not None:
            self.batch.end_compute_pass()
            self.batch.encoder.upload_texture_data(texture, 0, 0, pixels)
        else:
            texture.copy_from_numpy(pixels)
