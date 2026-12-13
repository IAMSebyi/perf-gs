# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from types import SimpleNamespace

import numpy as np
import pytest

from trainer.frontend.sampling import FisheyeGroupSampler, group_fisheye_training_views


def _entry(name=None, masked=True):
    return SimpleNamespace(source_name=name, remap=SimpleNamespace(valid_mask=True if masked else None))


def test_group_fisheye_faces_and_other_cameras():
    images = [_entry('a')] * 5 + [_entry('b')] * 5 + [_entry(), _entry('pano', False)]
    assert group_fisheye_training_views(images, range(12)) == [
        (0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10,), (11,),
    ]
    sampler = FisheyeGroupSampler('sadgs', images, range(12), 12, np.random.default_rng(12))
    assert set(sampler.next() for _ in range(4)) == {
        (0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10,), (11,),
    }


def test_group_rejects_incomplete_train_split():
    with pytest.raises(ValueError, match='split between train'):
        group_fisheye_training_views([_entry('same')] * 5, [0, 1, 2, 3])


def test_grouped_batch_memory_estimate_tracks_capacity_and_sh_degree():
    from trainer.backend.render.fisheye_batch import estimate_fisheye_batch_bytes

    assert estimate_fisheye_batch_bytes(128, 0, 8) == 14 * 128 * 8 + 4
    assert estimate_fisheye_batch_bytes(129, 1, 8) == 14 * 129 * 8 + 8 + 129 * 5 * 16
    assert estimate_fisheye_batch_bytes(129, 1, 4) < estimate_fisheye_batch_bytes(129, 1, 8)
