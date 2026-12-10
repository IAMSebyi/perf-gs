# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from pathlib import Path

import numpy as np
from PIL import Image

from trainer.common.metrics import masked_psnr, masked_ssim
from trainer.data.colmap import ColmapDataset, ColmapImageEntry
from trainer.data.dataset import simple_camera
from trainer.data.targets import TargetDataset, _tile_mask


def _scene(root: Path) -> ColmapDataset:
    camera = simple_camera(4, 2, (0.0, 0.0, 2.0))
    return ColmapDataset(
        images=[ColmapImageEntry(1, "view.png", camera)],
        image_dir=root / "images",
        initial_points={},
    )


def test_mask_combines_alpha_and_sidecar(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.zeros((2, 4, 4), dtype=np.uint8)
    image[..., :3] = 255
    image[..., 3] = [[255, 255, 0, 255], [255, 255, 255, 255]]
    Image.fromarray(image, mode="RGBA").save(image_dir / "view.png")
    mask = np.array([[255, 255, 255, 0], [255, 0, 255, 255]], dtype=np.uint8)
    Image.fromarray(mask, mode="L").save(mask_dir / "view.png.png")

    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=True, mask_mode="ignore")

    np.testing.assert_array_equal(
        targets.srgb[0][..., 3],
        [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]],
    )
    assert targets.mask_scales == [8.0 / 6.0]


def test_missing_sidecar_keeps_opaque_image(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = np.full((2, 4, 3), 127, dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(image_dir / "view.png")

    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False, mask_mode="segment")

    np.testing.assert_array_equal(targets.srgb[0][..., 3], np.ones((2, 4), dtype=np.float32))
    assert targets.mask_scales == [1.0]


def test_segment_and_ignore_preserves_three_mask_states(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.full((2, 4, 3), 127, dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(image_dir / "view.png")
    mask = np.array([[0, 100, 200, 255], [0, 127, 250, 251]], dtype=np.uint8)
    Image.fromarray(mask, mode="L").save(mask_dir / "view.png.png")

    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False,
                            mask_mode="segment_and_ignore")

    np.testing.assert_array_equal(
        targets.srgb[0][..., 3],
        [[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.5, 1.0]],
    )
    assert targets.mask_scales == [4.0 / 2.0]


def test_masked_metrics_ignore_invalid_pixels() -> None:
    target = np.full((16, 16, 3), 0.25, dtype=np.float32)
    rendered = target.copy()
    rendered[:, :8] = 1.0
    mask = np.zeros((16, 16), dtype=bool)
    mask[:, 8:] = True

    assert masked_psnr(rendered, target, mask) == 99.0
    np.testing.assert_allclose(masked_ssim(rendered, target, mask), 1.0)


def test_tile_mask_keeps_only_tiles_with_valid_pixels() -> None:
    mask = np.zeros((9, 17), dtype=np.float32)
    mask[8, 16] = 1.0

    np.testing.assert_array_equal(_tile_mask(mask, 17, 9), [0, 0, 0, 1])
