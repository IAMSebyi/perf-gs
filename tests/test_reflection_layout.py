# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Reflection/layout freeze: the Python <-> shader struct contract (slice 5).

buffers.py sizes every persistent NDBuffer from slangpy reflection of the shared
shader structs, so their byte layout is a hard Python<->shader contract. This
freezes the reflected size/stride/alignment of each struct AND proves the
neutral shared module (``common/types.slang`` — now the reflection source used
by Pipeline) agrees byte-for-byte with the optimizer module that previously
provided them (``optimizers/adam.slang``, which merely ``#include``s
types.slang). That makes the reflection repoint provably layout-preserving.
"""

from __future__ import annotations

import slangpy as spy

from trainer.backend.memory.buffers import _reflect_types
from trainer.backend.compute.device import SHADERS_DIR

# Frozen byte size per struct — all tightly packed float32 (stride == size):
# Gaussian3D=14, Projected2DGaussian=7, BlendData=10, AdamState=28 floats.
FROZEN_SIZES = {
    "Gaussian3D": 56,
    "Projected2DGaussian": 28,
    "BlendData": 40,
    "AdamState": 112,
}


def _types_module(device: spy.Device) -> spy.Module:
    return spy.Module.load_from_file(device, str(SHADERS_DIR / "common" / "types.slang"))


def test_types_module_reflects_all_layout_structs(gpu_device) -> None:
    """common/types.slang is a valid neutral reflection source for all 4 structs
    buffers.py needs (this is exactly what Pipeline now loads)."""
    t = _reflect_types(_types_module(gpu_device))  # raises if any missing
    assert all(x is not None for x in (t.gaussian, t.projected, t.blend, t.adam))


def test_frozen_struct_sizes(gpu_device) -> None:
    m = _types_module(gpu_device)
    for name, size in FROZEN_SIZES.items():
        bl = m.layout.find_type_by_name(name).buffer_layout
        assert bl.size == size, f"{name} size {bl.size} != frozen {size}"
        assert bl.stride == size, f"{name} stride {bl.stride} != frozen {size}"


def test_types_matches_adam_reflection(gpu_device) -> None:
    """The neutral module (types.slang) and the optimizer module (adam.slang,
    which #includes it) reflect byte-identical layouts, so repointing the
    reflection source from adam.slang to types.slang cannot change any buffer."""
    m_types = _types_module(gpu_device)
    m_adam = spy.Module.load_from_file(gpu_device, str(SHADERS_DIR / "optimizers" / "adam.slang"))
    for name in FROZEN_SIZES:
        a = m_adam.layout.find_type_by_name(name).buffer_layout
        t = m_types.layout.find_type_by_name(name).buffer_layout
        assert (t.size, t.stride, t.alignment) == (a.size, a.stride, a.alignment), name


def test_gaussian_layout_dtype_matches_reflection(gpu_device) -> None:
    layout = _reflect_types(_types_module(gpu_device)).gaussian_layout
    assert layout.float_count == 14
    assert layout.dtype.names == ("mean", "log_scale", "rot_quat", "opacity", "sh0")
    fields = layout.dtype.fields
    assert [(fields[name][1], fields[name][0].shape) for name in layout.dtype.names] == [
        (0, (3,)), (12, (3,)), (24, (4,)), (40, ()), (44, (3,))]
