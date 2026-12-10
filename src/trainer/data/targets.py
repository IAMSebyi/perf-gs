# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from trainer.backend.compute.execution import TILE_HEIGHT, TILE_WIDTH
from trainer.common.color import srgb_to_linear
from trainer.data.colmap import ColmapDataset, load_colmap_image
from trainer.data.parallel import default_workers_numbers, map_ordered


class TargetDataset:
    """Owns target loading, lazy linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool,
                 mask_mode: str = "none") -> None:
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        self._mask_mode = mask_mode
        self._mask_scales: list[float] = []
        self._mask_tiles: list[np.ndarray] = []
        # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
        started = time.time()
        workers = default_workers_numbers(len(scene.images))
        self._srgb = list(map_ordered(
            self._load_target, scene.images, workers=workers))
        self._mask_scales = [self._mask_scale(image) for image in self._srgb]
        if self._mask_mode == "ignore":
            self._mask_tiles = [
                _tile_mask(image[..., 3], width, height) for image in self._srgb]
        print(f"[data] loaded {len(self._srgb)} targets at {width}x{height} in "
              f"{time.time() - started:.1f}s ({workers} decode threads)", flush=True)
        self._linear_cache: dict[int, np.ndarray] = {}

    @property
    def srgb(self) -> list[np.ndarray]:
        return self._srgb

    @property
    def mask_scales(self) -> list[float]:
        return self._mask_scales

    @property
    def mask_tiles(self) -> list[np.ndarray]:
        return self._mask_tiles

    def _load_target(self, entry) -> np.ndarray:
        target = load_colmap_image(
            entry, self._scene.image_dir, self._width, self._height,
            load_alpha=self._use_alpha or self._mask_mode != "none")
        if self._mask_mode == "none":
            return target

        keep = load_training_mask(
            entry, self._scene.image_dir, self._width, self._height, self._mask_mode,
            target=target)
        rgba = np.empty((self._height, self._width, 4), dtype=np.float32)
        rgba[..., :3] = target[..., :3]
        rgba[..., 3] = keep
        return rgba

    def _mask_scale(self, target: np.ndarray) -> float:
        if self._mask_mode == "none":
            return 1.0
        kept = int(np.count_nonzero(target[..., 3] >= 0.99))
        total = self._width * self._height
        return float(total / kept) if kept else 1.0

    def host_image_bytes(self) -> dict[str, int]:
        return {"decoded_images_bytes": sum(image.nbytes for image in self._srgb),
                "linear_cache_bytes": sum(image.nbytes for image in self._linear_cache.values())}

    def linear(self, camera_index: int) -> np.ndarray:
        target = self._linear_cache.get(camera_index)
        if target is None:
            target = srgb_to_linear(self._srgb[camera_index][..., :3])
            self._linear_cache[camera_index] = target
        return target

    def write_ground_truths(self, cameras_dir: Path) -> None:
        """One ``cam_XX/gt.png`` per camera, skipping those already written."""
        started = time.time()
        written = sum(map_ordered(
            lambda pair: self._write_ground_truth(cameras_dir, *pair),
            enumerate(self._srgb)))
        if written:
            print(f"[data] wrote {written} ground-truth PNGs in "
                  f"{time.time() - started:.1f}s", flush=True)

    def _write_ground_truth(self, cameras_dir: Path, camera_index: int,
                            target: np.ndarray) -> int:
        camera_dir = cameras_dir / f"cam_{camera_index:02d}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        path = camera_dir / "gt.png"
        if path.exists():
            return 0
        if self._use_alpha and target.shape[-1] == 4:
            pixels = (target * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGBA").save(path)
        else:
            pixels = (target[..., :3] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(path)
        return 1


def load_training_mask(entry, image_dir: Path, width: int, height: int,
                       mask_mode: str = "none", target: np.ndarray | None = None) -> np.ndarray:
    if mask_mode == "none":
        return np.ones((height, width), dtype=np.float32)
    if target is None:
        target = load_colmap_image(entry, image_dir, width, height, load_alpha=True)
    alpha = target[..., 3] if target.shape[-1] == 4 else np.ones((height, width), np.float32)
    sidecar = _load_sidecar_mask(image_dir.parent / "masks", entry.image_name, width, height)
    if mask_mode == "segment_and_ignore" and sidecar is not None:
        sidecar_state = np.where(sidecar < 128.0 / 255.0, 0.0,
                                 np.where(sidecar < 251.0 / 255.0, 0.5, 1.0))
    elif mask_mode in ("segment", "segment_and_ignore"):
        sidecar_state = np.where(sidecar >= 0.5, 1.0, 0.5) if sidecar is not None else 1.0
    else:
        sidecar_state = np.where(sidecar >= 0.5, 1.0, 0.0) if sidecar is not None else 1.0
    alpha_state = np.where(alpha >= 0.5, 1.0,
                           0.5 if mask_mode in ("segment", "segment_and_ignore") else 0.0)
    return np.minimum(alpha_state, sidecar_state).astype(np.float32)


def _load_sidecar_mask(mask_dir: Path, image_name: str, width: int,
                       height: int) -> np.ndarray | None:
    candidates = (
        mask_dir / image_name,
        mask_dir / f"{image_name}.png",
        mask_dir / f"{Path(image_name).stem}_mask.png",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        return None
    with Image.open(path) as image:
        image = image.convert("L")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.float32) / 255.0


def _tile_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    tiles_x = (width + TILE_WIDTH - 1) // TILE_WIDTH
    tiles_y = (height + TILE_HEIGHT - 1) // TILE_HEIGHT
    result = np.zeros(tiles_x * tiles_y, dtype=np.uint32)
    for ty in range(tiles_y):
        y0, y1 = ty * TILE_HEIGHT, min(height, (ty + 1) * TILE_HEIGHT)
        for tx in range(tiles_x):
            x0, x1 = tx * TILE_WIDTH, min(width, (tx + 1) * TILE_WIDTH)
            if np.any(mask[y0:y1, x0:x1] >= 0.5):
                result[ty * tiles_x + tx] = 1
    return result
