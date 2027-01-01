# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tile-binned forward rasterization of the Gaussian primitives."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.execution import (
    CLUSTER_SIZE,
    RASTER_BUCKET_SIZE,
    TILE_HEIGHT,
    TILE_WIDTH,
)
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    PrimitiveStorage,
    RasterResources,
    SphericalHarmonicsResources,
)
from trainer.common.lens import COS4_SRGB_EXPONENT
from trainer.config.config import IterationContextualVariables, RasterConfig
from trainer.data.dataset import Camera

_CAMERA_BYTES = 144   # CameraData: two 4x4 matrices + image size, padded to 16 bytes
_CLUSTER_AABB_REFRESH_EVERY = 16
# Reserve at least 8 bits of the 32-bit fused (tile_id | depth) sort key for depth ordering.
_FUSED_BINNING_MAX_TILE_BITS = 24


class Rasterizer(ComputePass):
    """Projects, bins, depth-sorts and blends the splats of one view.

    Splats are depth-sorted once and their tile pairs emitted front to back, so the pair sort
    only orders tile indices. Keeps the uploaded camera and per-tile splat ids for the backward.
    """

    KERNELS = {
        "clear_textures": ("rasterize/tile_binned/clear.slang", "clearTextures"),
        "clear_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "clearTileRanges"),
        "clear_tile_ranges_and_counter": ("rasterize/tile_binned/tile_ranges.slang",
                                          "clearTileRangesAndCounter"),
        "bin_count": ("rasterize/tile_binned/bin_count.slang", "binCount"),
        "bin_project_emit": ("rasterize/tile_binned/bin_fused.slang", "binProjectEmit"),
        "bin_project_emit_sh": ("rasterize/tile_binned/bin_fused.slang", "binProjectEmitSH"),
        "gather_tile_counts": ("rasterize/tile_binned/depth_order.slang",
                               "gatherTileCountsByDepth"),
        "bin_emit": ("rasterize/tile_binned/bin_emit.slang", "binEmit"),
        "bin_emit_splats": ("rasterize/tile_binned/bin_emit.slang", "binEmitSplats"),
        "prepare_pair_args": ("densify/copy_active.slang", "prepareActiveCopyArgs"),
        "prepare_depth_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "identify_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "identifyTileRanges"),
        "identify_tile_ranges_shifted": ("rasterize/tile_binned/tile_ranges.slang",
                                         "identifyTileRangesShifted"),
        "bucket_count": ("rasterize/tile_binned/bucket_count.slang", "bucketCount"),
        "forward": ("rasterize/tile_binned/forward.slang", "forwardRasterize"),
        "forward_fast": ("rasterize/tile_binned/forward_fast.slang", "forwardRasterizeFast"),
    }
    SH_KERNELS = {"sh_forward": ("rasterize/tile_binned/sh_forward.slang", "shForward")}
    CULL_KERNELS = {
        "build_cluster_aabb": ("rasterize/cluster_cull.slang", "buildClusterAABB"),
        "cull_clusters_frustum": ("rasterize/cluster_cull.slang", "cullClustersFrustum"),
    }
    LPT_KERNELS = {
        "lpt_clear_hist": ("rasterize/tile_binned/lpt_tiles.slang", "clearTileHist32"),
        "lpt_hist": ("rasterize/tile_binned/lpt_tiles.slang", "tileHist32"),
        "lpt_scan_hist": ("rasterize/tile_binned/lpt_tiles.slang", "scanTileHist32"),
        "lpt_scatter_order": ("rasterize/tile_binned/lpt_tiles.slang", "scatterTileOrder32"),
    }

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 kernels: KernelLibrary, *, primitive: PrimitiveStorage,
                 raster: RasterResources, sh: SphericalHarmonicsResources | None,
                 scan: PrefixScan, sort: RadixSort, config: RasterConfig,
                 width: int, height: int, num_tiles_x: int, num_tiles_y: int,
                 capacity: int, fast_forward: bool = False) -> None:
        extra = []
        if sh is not None:
            extra.append(self.SH_KERNELS)
        if raster.batch_views > 1:
            extra.append({"prepare_batch_args": ("densify/densify_dispatch.slang", "prepareBatchBinArgs")})
        if config.cluster_cull:
            extra.append(self.CULL_KERNELS)
        self._lpt_enabled = (
            fast_forward and raster.tile_order is not None and raster.tile_hist is not None
        )
        if self._lpt_enabled:
            extra.append(self.LPT_KERNELS)
        super().__init__(commands, kernels, extra_kernels=extra)
        self._primitive = primitive
        self.raster = raster
        self._sh = sh
        self._scan = scan
        self._sort = sort
        self._depth_sort = RadixSort(commands, kernels, raster.depth_sort)
        self.config = config
        self.natural_vignetting: float = 0.0  # Existing False/True map to flat/full strength.
        self.width = width
        self.height = height
        self.max_width, self.max_height = width, height
        self.num_tiles_x = num_tiles_x
        self.num_tiles_y = num_tiles_y
        self._capacity = capacity
        self._fast_forward = fast_forward
        self._cluster_aabb_dirty = True
        self._cluster_aabb_age = 0
        self._cluster_aabb_refresh_every = _CLUSTER_AABB_REFRESH_EVERY
        self.depth_scale: float = 2.0
        self.last_used_fused_binning: bool = False
        self.last_views = 1
        self.camera_buffer = device.create_buffer(
            size=_CAMERA_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            label="camera_data",
        )
        self._camera_data = np.empty(36, dtype=np.float32)
        self._camera_bytes = self._camera_data.view(np.uint8)
        self._batch_cam_staging = device.create_buffer(
            size=4 * _CAMERA_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            label="batch_camera_staging",
        )
        self._batch_camera = self._batch_cam_staging
        if config.split_batch_pairs and raster.batch_views == 2:
            self._tail_cameras = device.create_buffer(
                size=2 * _CAMERA_BYTES,
                usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                label="batch_tail_cameras")
        self._batch_cam_data = np.empty((4, 36), dtype=np.float32)
        self._batch_cam_bytes = self._batch_cam_data.view(np.uint8)
        self.sorted_values = sort.resources.values

    def invalidate_cluster_aabbs(self) -> None:
        """Mark cached cluster AABBs stale after any primitive mutation or reorder."""
        self._cluster_aabb_dirty = True

    @property
    def num_tiles(self) -> int:
        return self.num_tiles_x * self.num_tiles_y

    def upload_camera(self, camera: Camera) -> None:
        width, height = camera.image_size
        if width > self.max_width or height > self.max_height:
            raise ValueError(
                f"camera resolution {camera.image_size} does not match pipeline "
                f"capacity {(self.max_width, self.max_height)}")
        self.width, self.height = width, height
        self.num_tiles_x = (width + TILE_WIDTH - 1) // TILE_WIDTH
        self.num_tiles_y = (height + TILE_HEIGHT - 1) // TILE_HEIGHT
        data = self._camera_data
        data[0:16] = camera.view_matrix.reshape(-1)
        data[16:32] = camera.proj_matrix.reshape(-1)
        data[32] = self.width
        data[33] = self.height
        data[34] = COS4_SRGB_EXPONENT * self.natural_vignetting
        data[35] = 0.0
        self.camera_buffer.copy_from_numpy(self._camera_bytes)

    def upload_camera_batch(self, cameras: list[Camera]) -> None:
        """Stage up to 4 cameras into GPU memory once for a single-submit multi-view batch."""
        n = len(cameras)
        assert 1 <= n <= 4
        buf = self._batch_cam_data
        vig = COS4_SRGB_EXPONENT * self.natural_vignetting
        for i, cam in enumerate(cameras):
            w, h = cam.image_size
            if w > self.max_width or h > self.max_height:
                raise ValueError(
                    f"camera resolution {cam.image_size} does not match pipeline "
                    f"capacity {(self.max_width, self.max_height)}")
            row = buf[i]
            row[0:16] = cam.view_matrix.reshape(-1)
            row[16:32] = cam.proj_matrix.reshape(-1)
            row[32] = w
            row[33] = h
            row[34] = vig
            row[35] = 0.0
        self._batch_cam_staging.copy_from_numpy(self._batch_cam_bytes[:n])

    def camera_for_views(self, views: int) -> spy.Buffer:
        return self._batch_camera if views > 1 else self.camera_buffer

    def record(self, camera: Camera, contextual: IterationContextualVariables,
               *, compact_box_mult: float = 1.0, emit_active_bits: bool = True,
               camera_slot: int | None = None, views: int = 1) -> None:
        if views > self.raster.batch_views or views < 1:
            raise ValueError("Insufficient batched raster capacity")
        tail_pair = self.config.split_batch_pairs and views == 2 and camera_slot == 3
        if views > 1 and ((camera_slot != views - 1 and not tail_pair)
                          or not emit_active_bits or not self.config.fused_binning):
            raise ValueError("Batched raster requires staged cameras, fused binning and active bits")
        if views > 1 and (self._sh is None or not self._fast_forward or contextual.hardness_value != 1.0):
            raise ValueError("Batch raster requires fast SH rasterization")
        if camera_slot is None:
            self.upload_camera(camera)
        else:
            width, height = camera.image_size
            self.width, self.height = width, height
            self.num_tiles_x = (width + TILE_WIDTH - 1) // TILE_WIDTH
            self.num_tiles_y = (height + TILE_HEIGHT - 1) // TILE_HEIGHT
            batch = self._commands.batch
            assert batch is not None
            batch.end_compute_pass()
            self._batch_camera = self._batch_cam_staging
            if tail_pair:
                self._batch_camera = self._tail_cameras
                batch.encoder.copy_buffer(
                    self._tail_cameras, 0, self._batch_cam_staging, 2 * _CAMERA_BYTES, 2 * _CAMERA_BYTES)
            batch.encoder.copy_buffer(
                self.camera_buffer, 0,
                self._batch_cam_staging, camera_slot * _CAMERA_BYTES, _CAMERA_BYTES)
        k, r = self._k, self.raster
        primitive, config = self._primitive, self.config
        num_tiles, capacity = self.num_tiles * views, self._capacity
        camera_buffer = self.camera_for_views(views)

        tile_bits = max(1, (num_tiles - 1).bit_length())
        # Dense view offsets avoid holes in the tile scans. Reserve the full
        # view + tile bit budget to keep the depth guard conservative.
        budget_bits = max(1, (self.num_tiles - 1).bit_length()) + (views - 1).bit_length()
        use_fused_binning = (config.fused_binning and budget_bits <= _FUSED_BINNING_MAX_TILE_BITS)
        self.last_used_fused_binning = use_fused_binning
        self.last_views = views
        pairs = self._sort.resources
        pair_count = self._scan.resources.total
        args = r.depth_sort.dispatch_args

        with self._marker_group("clear"):
            if views == 1:
                self._dispatch(k.clear_textures, "clear_textures",
                    thread_count=[self.width, self.height, 1],
                    output_image=r.output_image,
                    gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                    frame_dim=spy.uint2(self.width, self.height))
            if use_fused_binning:
                self._dispatch(k.clear_tile_ranges_and_counter, "clear_tile_ranges_and_counter",
                    thread_count=[num_tiles, 1, 1],
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    pair_total=pair_count.storage,
                    num_tiles=num_tiles)
            else:
                self._dispatch(k.clear_tile_ranges, "clear_tile_ranges",
                    thread_count=[num_tiles, 1, 1],
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    num_tiles=num_tiles)

        if config.cluster_cull:
            num_clusters = (capacity + CLUSTER_SIZE - 1) // CLUSTER_SIZE
            with self._marker_group("cluster_cull"):
                if self._cluster_aabb_dirty or self._cluster_aabb_age >= self._cluster_aabb_refresh_every:
                    self._dispatch(k.build_cluster_aabb, "build_cluster_aabb",
                        thread_count=[num_clusters * CLUSTER_SIZE, 1, 1],
                        gaussians=primitive.values.storage,
                        num_gaussians_counter=primitive.active_count.storage,
                        cluster_aabb_min=r.cluster_aabb_min.storage,
                        cluster_aabb_max=r.cluster_aabb_max.storage,
                        max_splats=capacity,
                        num_clusters=num_clusters)
                    self._cluster_aabb_dirty = False
                    self._cluster_aabb_age = 0
                else:
                    self._cluster_aabb_age += 1
                self._dispatch(k.cull_clusters_frustum, "cull_clusters_frustum",
                    thread_count=[num_clusters, views, 1],
                    cluster_aabb_min=r.cluster_aabb_min.storage,
                    cluster_aabb_max=r.cluster_aabb_max.storage,
                    camera=camera_buffer,
                    cluster_visible=r.cluster_visible.storage,
                    num_clusters=num_clusters)

        if use_fused_binning:
            cap_bits = 24 if config.fused_binning_3pass else 32
            depth_bits = max(1, min(int(config.fused_binning_depth_bits), max(1, cap_bits - budget_bits)))
            key_bits = tile_bits + depth_bits
            # Batched scoring reads active bits. The projection and tile-count
            # buffers only have room for one view.
            write_struct = int(
                views == 1 and contextual.densification_variables is not None
                and contextual.densification_variables.structure_tensor_texture is not None
            )
            with self._marker_group("bin_count"):
                prepare = k.prepare_batch_args if views > 1 else k.prepare_depth_args
                self._dispatch(prepare, "live_dispatch_args", thread_count=[1, 1, 1],
                    count_buf=primitive.active_count.storage, dispatch_args=args.storage,
                    max_splats=capacity, **({"views": views} if views > 1 else {}))
                fused_kwargs = dict(
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    camera=camera_buffer,
                    projected_2d=r.projected_2d.storage,
                    blend_data=r.blend_data.storage,
                    tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                    pair_total=pair_count.storage,
                    tile_keys=pairs.keys_lo.storage,
                    values=pairs.values.storage,
                    active_bits=r.tile_count_by_depth.storage,
                    cluster_visible=r.cluster_visible.storage,
                    filter_3D=primitive.filter_3d.storage,
                    mip_enabled=1 if config.mip_enabled else 0,
                    kernel_size=config.kernel_size,
                    z_near=config.z_near_cull,
                    compact_box_mult=compact_box_mult,
                    depth_bits=depth_bits,
                    depth_scale=self.depth_scale,
                    write_structure_data=write_struct,
                    emit_active_bits=1 if emit_active_bits else 0,
                    max_sort_pairs=pairs.capacity,
                    max_splats=capacity,
                )
                if self._sh is not None:
                    self._dispatch_indirect(k.bin_project_emit_sh, "bin_project_emit_sh", args,
                        features_rest=self._sh.features_rest.storage,
                        active_sh_degree=contextual.sh_degree,
                        rest_floats=self._sh.rest_floats,
                        **fused_kwargs)
                else:
                    self._dispatch_indirect(k.bin_project_emit, "bin_project_emit", args,
                        **fused_kwargs)

            with self._marker_group("radix_sort"):
                sorted_tiles, _, sorted_values = self._sort.sort(pair_count, key_bits=key_bits)

            with self._marker_group("identify_tile_ranges"):
                self._dispatch(k.prepare_pair_args, "pair_dispatch_args", thread_count=[1, 1, 1],
                    count_buf=pair_count.storage, dispatch_args=args.storage,
                    record_words=1, max_splats=pairs.capacity)
                self._dispatch_indirect(k.identify_tile_ranges_shifted, "identify_tile_ranges_shifted", args,
                    tile_keys=sorted_tiles.storage,
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    n_buf=pair_count.storage,
                    num_tiles=num_tiles,
                    depth_bits=depth_bits)
            self.sorted_values = sorted_values
        else:
            with self._marker_group("bin_count"):
                self._dispatch(k.bin_count, "bin_count",
                    thread_count=[capacity, 1, 1],
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    camera=camera_buffer,
                    projected_2d=r.projected_2d.storage,
                    blend_data=r.blend_data.storage,
                    tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                    depth_keys=r.depth_sort.keys_lo.storage,
                    depth_ids=r.depth_sort.values.storage,
                    depth_count=r.depth_count.storage,
                    cluster_visible=r.cluster_visible.storage,
                    filter_3D=primitive.filter_3d.storage,
                    mip_enabled=1 if config.mip_enabled else 0,
                    kernel_size=config.kernel_size,
                    z_near=config.z_near_cull,
                    compact_box_mult=compact_box_mult,
                    max_splats=capacity)

            if self._sh is not None:
                with self._marker_group("sh_forward"):
                    self._dispatch(k.sh_forward, "sh_forward",
                        thread_count=[capacity, 1, 1],
                        gaussians=primitive.values.storage,
                        num_gaussians_counter=primitive.active_count.storage,
                        camera=camera_buffer,
                        features_rest=self._sh.features_rest.storage,
                        tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                        blend_data=r.blend_data.storage,
                        active_sh_degree=contextual.sh_degree,
                        rest_floats=self._sh.rest_floats,
                        max_splats=capacity)

            with self._marker_group("depth_sort"):
                _, _, depth_sorted_ids = self._depth_sort.sort(r.depth_count, key_bits=32)
                self._dispatch(k.gather_tile_counts, "gather_tile_counts",
                    thread_count=[capacity, 1, 1],
                    depth_sorted_ids=depth_sorted_ids.storage,
                    depth_count=r.depth_count.storage,
                    tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                    tile_count_by_depth=r.tile_count_by_depth.storage,
                    max_splats=capacity)

            with self._marker_group("scan_tile_offsets"):
                self._scan.scan(n=capacity, in_buf=r.tile_count_by_depth,
                                out_buf=r.pair_offset_by_depth)

            with self._marker_group("bin_emit"):
                emit_kwargs = dict(
                    blend_data=r.blend_data.storage,
                    camera=camera_buffer,
                    depth_sorted_ids=depth_sorted_ids.storage,
                    depth_count=r.depth_count.storage,
                    pair_offset_by_depth=r.pair_offset_by_depth.storage,
                    pair_total=pair_count.storage,
                    tile_keys=pairs.keys_lo.storage,
                    values=pairs.values.storage,
                    compact_box_mult=compact_box_mult,
                    max_sort_pairs=pairs.capacity)
                if config.bin_emit_mode == "splat":
                    self._dispatch(k.prepare_depth_args, "depth_dispatch_args", thread_count=[1, 1, 1],
                        count_buf=r.depth_count.storage, dispatch_args=args.storage,
                        max_splats=capacity)
                    self._dispatch_indirect(k.bin_emit_splats, "bin_emit_splats", args, **emit_kwargs)
                    self._dispatch(k.prepare_pair_args, "pair_dispatch_args", thread_count=[1, 1, 1],
                        count_buf=pair_count.storage, dispatch_args=args.storage,
                        record_words=1, max_splats=pairs.capacity)
                else:
                    self._dispatch(k.prepare_pair_args, "pair_dispatch_args", thread_count=[1, 1, 1],
                        count_buf=pair_count.storage, dispatch_args=args.storage,
                        record_words=1, max_splats=pairs.capacity)
                    self._dispatch_indirect(k.bin_emit, "bin_emit", args, **emit_kwargs)

            with self._marker_group("radix_sort"):
                # Pairs arrive front to back, so the stable sort only needs the tile index's bits.
                sorted_tiles, _, sorted_values = self._sort.sort(pair_count, key_bits=tile_bits)

            with self._marker_group("identify_tile_ranges"):
                self._dispatch_indirect(k.identify_tile_ranges, "identify_tile_ranges", args,
                    tile_keys=sorted_tiles.storage,
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    n_buf=pair_count.storage,
                    num_tiles=num_tiles)
            self.sorted_values = sorted_values

        with self._marker_group("bucket_scan"):
            self._dispatch(k.bucket_count, "bucket_count",
                thread_count=[num_tiles, 1, 1],
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                bucket_count=r.bucket_count.storage,
                num_tiles=num_tiles)
            self._scan.scan(n=num_tiles, in_buf=r.bucket_count,
                            out_buf=r.bucket_offsets, total_buf=r.bucket_offset_total)

        with self._marker_group("rasterize"):
            if self._fast_forward and contextual.hardness_value == 1.0:
                if self._lpt_enabled:
                    with self._marker_group("lpt_tile_schedule"):
                        self._dispatch(k.lpt_clear_hist, "lpt_clear_hist",
                            thread_count=[32, 1, 1],
                            tile_hist=r.tile_hist.storage)
                        self._dispatch(k.lpt_hist, "lpt_hist",
                            thread_count=[num_tiles, 1, 1],
                            bucket_count=r.bucket_count.storage,
                            tile_hist=r.tile_hist.storage,
                            num_tiles=num_tiles)
                        self._dispatch(k.lpt_scan_hist, "lpt_scan_hist",
                            thread_count=[32, 1, 1],
                            tile_hist=r.tile_hist.storage)
                        self._dispatch(k.lpt_scatter_order, "lpt_scatter_order",
                            thread_count=[num_tiles, 1, 1],
                            bucket_count=r.bucket_count.storage,
                            tile_hist=r.tile_hist.storage,
                            tile_order=r.tile_order.storage,
                            num_tiles=num_tiles)
                # One thread per vertical pixel pair, groupshared 32-splat buckets.
                self._dispatch(k.forward_fast, "forward_fast",
                    thread_count=[num_tiles * RASTER_BUCKET_SIZE, 1, 1],
                    views=views,
                    use_tile_order=1 if self._lpt_enabled else 0,
                    blend_data=r.blend_data.storage,
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    sorted_gaussian_ids=sorted_values.storage,
                    camera=camera_buffer,
                    bucket_offsets=r.bucket_offsets.storage,
                    tile_order=(r.tile_order if r.tile_order is not None else r.bucket_count).storage,
                    raster_checkpoints=r.raster_checkpoints.storage,
                    output_image=r.output_image,
                    gaussian_count_per_pixel=r.gaussian_count_per_pixel)
            else:
                # One warp per tile, two pixels per lane, two vertically adjacent tiles per workgroup.
                self._dispatch(k.forward, "forward",
                    thread_count=[self.num_tiles_x * TILE_WIDTH,
                                  (self.num_tiles_y + 1) // 2 * TILE_HEIGHT, 1],
                    blend_data=r.blend_data.storage,
                    tile_start=r.tile_start.storage,
                    tile_end=r.tile_end.storage,
                    sorted_gaussian_ids=sorted_values.storage,
                    camera=camera_buffer,
                    bucket_offsets=r.bucket_offsets.storage,
                    raster_checkpoints=r.raster_checkpoints.storage,
                    output_image=r.output_image,
                    gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                    extinction_hardness=contextual.hardness_value)
