# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Separate per-view gradient buffers used for a grouped fisheye Adam step."""
from trainer.backend.compute.execution import CLUSTER_SIZE
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import GRAD_SCALAR_COMPONENTS, _Alloc
from trainer.common.sh import sh_rest_coeffs


def estimate_fisheye_batch_bytes(capacity: int, sh_degree: int, fixed_bytes: int) -> int:
    """Scratch buffers for grouped parameter gradients, visibility and SH."""
    rest_floats = sh_rest_coeffs(sh_degree) * 3
    rest_words = (rest_floats + 1) // 2
    clusters = (capacity + CLUSTER_SIZE - 1) // CLUSTER_SIZE
    return (len(GRAD_SCALAR_COMPONENTS) * capacity * fixed_bytes
            + clusters * 4 + capacity * rest_words * 16)


class FisheyeGradientAccumulator(ComputePass):
    KERNELS = {
        'add_fixed': ('optimizers/fisheye_batch.slang', 'accumulateFixed'),
        'restore_fixed': ('optimizers/fisheye_batch.slang', 'restoreFixed'),
        'add_rest': ('optimizers/fisheye_batch.slang', 'accumulateRest'),
        'visibility': ('optimizers/fisheye_batch.slang', 'accumulateVisibility'),
    }

    def __init__(self, pipeline):
        super().__init__(pipeline.commands, pipeline.kernels)
        self.pipeline = pipeline
        self.capacity = pipeline.max_splats
        alloc = _Alloc(pipeline.device, pipeline.width, pipeline.height,
                       fixed_point_format(pipeline.slang_session).buffer_dtype)
        self.sums = {name: alloc.fixed_buffer('fisheye.' + name, self.capacity)
                     for name in pipeline.buffers.gradients.params}
        self.clusters = (self.capacity + CLUSTER_SIZE - 1) // CLUSTER_SIZE
        self.visible = alloc.uint_buffer('fisheye.visible', self.clusters)
        sh = pipeline.buffers.sh
        self.rest_count = self.capacity * sh.feat_uints if sh is not None else 0
        extra_bytes = (len(self.sums) * self.capacity * fixed_point_format(pipeline.slang_session).dtype().itemsize
                       + self.clusters * 4 + self.rest_count * 16)
        print(f"[memory] fisheye batch accumulation: {extra_bytes / 1024**2:.1f} MiB "
              "additional GPU memory")
        self.rest = alloc.typed_buffer('fisheye.rest', 'float2', self.rest_count) if self.rest_count else None
        self.rest_face = alloc.typed_buffer('fisheye.rest_face', 'float2', self.rest_count) if self.rest_count else None

    def accumulate(self, first):
        p = self.pipeline
        for name, buf in p.buffers.gradients.params.items():
            self._dispatch(self._k.add_fixed, 'fisheye_add', thread_count=[self.capacity, 1, 1],
                           current=buf.storage, sum=self.sums[name].storage,
                           count=self.capacity, first=int(first))
        self._dispatch(self._k.visibility, 'fisheye_visibility', thread_count=[self.clusters, 1, 1],
                       visible=p.buffers.raster.cluster_visible.storage, combined=self.visible.storage,
                       count=self.clusters, first=int(first))
        if self.rest_count:
            self._dispatch(self._k.add_rest, 'fisheye_add_rest', thread_count=[self.rest_count, 1, 1],
                           current=self.rest_face.storage, sum=self.rest.storage,
                           visible=p.buffers.raster.cluster_visible.storage,
                           num_gaussians_counter=p.buffers.primitive.active_count.storage,
                           words_per_splat=p.buffers.sh.feat_uints, count=self.rest_count, first=int(first))

    def restore(self):
        p = self.pipeline
        for name, buf in p.buffers.gradients.params.items():
            self._dispatch(self._k.restore_fixed, 'fisheye_restore', thread_count=[self.capacity, 1, 1],
                           current=buf.storage, sum=self.sums[name].storage, count=self.capacity)
