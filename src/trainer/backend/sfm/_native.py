# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Optional loader for the native C++20/nanobind SfM accelerator extension."""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def _load_sfm_accel():
    try:
        import perf_gs_sfm_cpp  # type: ignore[import-not-found]
        return perf_gs_sfm_cpp
    except ImportError:
        return None


def get_sfm_accel():
    """Return the compiled ``perf_gs_sfm_cpp`` module or ``None`` if disabled/unavailable."""
    if os.environ.get("PERF_GS_DISABLE_CPP_SFM") == "1":
        return None
    return _load_sfm_accel()
