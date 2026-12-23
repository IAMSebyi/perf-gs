# InstantGS → PERF-GS implementation plan

Goal: improve the Vulkan/Slang training speed–quality frontier, with subsecond training at comparable Mip-NeRF 360 quality as the eventual target. Keep the current presets available as controls while developing the new path. Measure each change before making it a default. The plan is based on [InstantGS](https://arxiv.org/abs/2612.29510), the local implementation at `D:/InstantGS` (commit `3badeb6`), and the GPU timings collected in `outputs/train/instantgs_analysis_balanced`.

## Benchmark contract

| Scene | Local dataset | Downsample | Train/test views |
|---|---|---:|---:|
| Bicycle | `datasets/360_v2/bicycle` | 4 | 169/25 |
| Truck | `D:/truck` | 2 | 220/32 |

Use Vulkan, seed 42, Balanced first, one experiment at a time, fixed capacity and image-residency policy for each comparison. The first screen is 3,000 steps for changes to individual kernels, followed by short-recipe tests at 1,000–1,600 optimizer updates. Evaluate at the standard resolution using complete Gaussian footprints, and additionally test exported PLYs in the common renderer before promoting a new preset. Record train-loop wall time including final drain, setup time, PSNR, SSIM, final population, peak sort pairs, overflow counts, and VRAM. LPIPS and RGB8 Graphdeco comparison are required for the larger benchmark when the evaluator is available.

Example command for a single run:

```powershell
.\.venv\Scripts\python.exe -m trainer.frontend.app --scene datasets/360_v2/bicycle --downsample 4 --preset balanced --seed 42 --backend vulkan --no-viewer --final-test-psnr --run-report --run-name instantgs_trial_bicycle
```

For subsequent paired experiments, use the development-scene ablation runner (each invocation records the two runs, their console logs and a CSV in `outputs/instantgs_ablation`):

```powershell
.\.venv\Scripts\python.exe scripts/running/instantgs_ablation.py --name ssim3 --truck D:/truck -- --ssim-window 3
```

Suggested decision thresholds are below. They guide experimental selection and can be relaxed when a measured point improves the speed–quality frontier.

- Exact optimizations: existing GPU correctness tests pass, PSNR/SSIM within normal run-to-run variation (approximately 0.05 dB and 0.001), and repeatable stage or loop improvement.
- Approximate optimizations: aim for at most 0.15 dB PSNR and 0.005 SSIM loss per scene at matched steps, or demonstrate a superior speed–quality point. Inspect both scenes for holes, edge artifacts, foliage, thin structures and geometry errors.
- All configurations: finite parameters and gradients; zero pair overflow; compatible PLY export; record capacity and memory changes. Repeat winners at seeds 42 and 43, then run all nine Mip-NeRF 360 scenes and both Tanks & Temples scenes before selecting defaults.
- Distinguish algorithm quality, steady-state kernel speed and end-to-end startup. Profile with `--stage-timing-every 250` in a separate run, since the timing probes add synchronization. Compare unprofiled loop times for release claims.

## Ordered checkpoints

| Phase | Component and concrete changes | Verification and advancement criterion |
|---|---|---|
| 0 | Measure stock Balanced on both scenes. Retain the previous Bicycle 12-sample GPU profile and create fresh unprofiled controls. Establish an experiment log. | Both holdout splits verified, comparable metrics and zero overflow. Baseline from the same GPU, dataset and config. |
| 1A | Compact binning (`--compact-box-mult` 1.0/0.75/0.5/0.25), optional switch to complete coverage after densification (`--compact-box-until`). Change the shared ellipse builder used by count and emit, and use full coverage in offline evaluation. | GPU test count/emit agreement on partial tiles and full-coverage evaluation. Compare pair counts and train wall time. Check final full-footprint PSNR to detect dependence on a truncated renderer. |
| 1B | Fused 3×3 SSIM/L1/L2 gradient. Keep all intermediate maps in workgroup memory with a two-texel pixel apron. Preserve the existing alpha and STBN behavior, including zero-padding and normalization. Keep 11×11 for evaluation. Test restoring 11×11 for final refinement (`--ssim-window-until`). | NumPy gradient agreement on square and odd image sizes, STBN masking and alpha/L2 checks, exact switch to the 11×11 reference. Benchmark the loss stage and overall quality independently from compact binning. |
| 2 | Optimizer-guided pruning. Read opacity second moment from `AdamState`, compute Fisher sensitivity `v/(1-opacity)^2`, with a denominator floor and bias correction for the moment age. Exclude new/untested children and parents selected for a split. Rank eligible candidates on GPU and use existing compaction. Test 10%, 25% per structure pass. | Verify known scores, ties, moment reset, survivor count and identity, and Morton/SH/Adam carry. Compare with blend-weight pruning and final RGB removal scoring; validate population and loss jumps. |
| 3 | Evidence-guided splitting: accumulate structure-frequency, visibility and residual evidence at a 3×3×3 lattice per candidate parent. Compact probe storage and collect selectively. Apply mask before child-count allocation and family ranking, preserving at least one valid child or parent when all probes reject. Port long-axis split/conflicting-gradient weighting and never-visible removal where beneficial. | Synthetic anisotropic parent with selective children, axis mapping for even and odd subdivision counts, capacity and carry correctness. Compare children per event, PSNR/SSIM and memory; no density explosion. |
| 4 | Convergence recipe: parameterize Adam beta1/beta2 and independent LR schedules, opacity entropy (zero/one attraction), decoupled scale shrink and late EMA. Use InstantGS schedule as initial candidate (1,000 steps, 40-step AbsGS, 200-step structure splits, SH at 150/350/550). Add datasets' loss-weight settings, tune quantities in PERF-GS normalization. | Scalar optimizer reference including bias correction and moments; finite-difference regularizers, EMA preserves geometry. Test quality at matched 1,000/1,600 steps before and after each recipe modification. |
| 5 | Progressive resolution: cache targets and structure fields at scales 4/2/1 relative to benchmark resolution, with matching camera intrinsics and per-stage pixel normalization. Allocate raster scratch for maximum stage or resize only image-dependent resources. Share primitive, optimizer, density, SH and full-resolution Mip filter state across transitions. | Verify projection at odd resolutions, gradients/resolution scaling, uninterrupted optimizer state and full-resolution evaluation. Compare 400/200/400 stage schedule vs 1,000 full-resolution steps. Profile setup and training separately. |
| 6A | Implement mathematically correct mini-batches of 2 and 4 cameras through sequential recording first, accumulating per-view gradients before one Adam update. Preserve view-specific SH/projection seeds, absolute screen gradients per view, per-view visibility, PPISP and STBN semantics. Prepack camera and LR tables. | Batch=1 parity; batch=2 gradient is mean of the same frozen-parameter single-view gradients (including SH and Mip); one optimizer step per batch; correct visibility/Adam behavior. Measure convergence at matched view counts and updates. |
| 6B | True batched rasterization: flatten `(view, tile)` to one tile ID, compact visible `(view, splat)` records, one bin/sort/forward/loss/backward dispatch per batch. Aggregate per-view gradients by splat. Cap memory for up to 8 views; use phase-dependent batch size and safe overflow detection/retry. | Compare batched forward, gradients and optimizer state against phase 6A; correct odd dimensions/view boundaries. Measure time per view at 1/2/4/8 and peak memory. Aim for 1,000 batched steps and 1,600-step Quality. |
| 7 | Raster kernels: compare 8×8 with 16×8 tiles, process heavy tiles first through count buckets and reuse a previous view's tile order while valid. Split heavy forward tiles into segments with compositing prefix, retain per-bucket checkpoints, compare 16/32/64-splat backward buckets. Implement half2 alpha/blend arithmetic with FP32 precision where accumulation or transmittance demands it. Add pixel-parallel backward with reductions in register/shared memory; then use `linalg.CoopMat` FP16→FP32 for gradient reductions on supporting Vulkan devices. | Compare against the scalar FP32 path on gradients, early-out index/checkpoint consistency and occluded splats. Check subgroup 32/64, odd edges, STBN, overflow and high opacity. Microbenchmark fixed trained models, then A/B full training. Keep portable fallback. |
| 8 | Fused optimizer and memory layout: combine projection/SH backward with Adam and regularization after all views reduce. Skip truly non-contributing splats while maintaining consistent moment semantics. Convert SH parameters to coalesced SoA, then test MXINT8 shared exponents and MXFP8 moments in 32-splat blocks (not every GPU requires native FP8). Quantize/dequantize coherently during split, prune and Morton reorder; preserve standard PLY values. | Compare gradients/updates and moment resets/reorder with current FP32/BF16. Precision ablation FP16/BF16 → INT8/FP8; memory and PSNR tests on both scenes, render/export round trip. |
| 9 | GPU execution overhaul: replace per-step camera uploads with indexed GPU tables, update uniforms via precomputed schedule, merge setup/clear dispatches, use active-count indirect dispatch instead of capacity where possible. Optimize structure-tensor precomputation/cache, compact projected visibility, compare packed 64-bit tile/depth/index sort against existing stable depth+tile sort, implement dynamic pair capacity with no silent dropping. Batch command recording and investigate backend command reuse. | Profile CPU/GPU idle, command count, memory traffic, pair sorting and setup; check exact depth ties, overflow/retry, cancellation and repeated runs. Keep low-memory path for laptops. |
| 10 | Combine Pareto winners: schedule + density + fused loss + batching + raster + storage, then compare InstantGS bounding-box-face seeding against PERF-GS stereo init and combine with STBN selectively (e.g. at full resolution). Add experimental presets after results stabilize. | Compare speed and quality to stock Balanced/Ultrafast/Quality on both scenes. Repeat on same hardware including InstantGS, then full benchmark with full-footprint PLY evaluation. Longer-term targets on RTX 5090: under 1 s at ≥27.3 dB mean on Mip-NeRF 360, and a Quality point near 28.17 dB in 2.4 s or better. |

Some phases can proceed independently once the baseline is established. The CPU-side sequence in 6A is a correctness reference for 6B. The existing per-splat backward is the reference for the alternate rasterizer in phase 7, and retaining FP32/BF16 is the reference for the quantization in phase 8.

## Next implementation entry points

- Selective child creation: `shaders/densify/score_structure_aware.slang`, `decide_actions_structure.slang`, and `split_anisotropic.slang`. Extend structure resources with a candidate/probe mask, use its retained-child count when estimating family headroom, and carry the evidence correctly through `scatter_compact` and Morton reorder. Start with a synthetic one-parent test, then compare per-event counts from the ablation CSV and `densify_log.jsonl`.
- Progressive scale: `src/trainer/data/targets.py`, `frontend/app.py`, `backend/render/pipeline.py` and `backend/memory/buffers.py`. Stage image sizes/targets and camera intrinsics explicitly. Establish one authoritative active image size for binning, loss, backwards and normalized statistics. Keep the 3D Mip filter defined from full-resolution training cameras. Render at full resolution for every held-out checkpoint. Compare a 400/200/400 schedule against the existing full-resolution 1,000-step recipe before attempting multi-view kernels.
- Batching: `frontend/sampling.py`, `frontend/schedule.py`, `backend/render/pipeline.py`, `backend/render/backward.py`, `shaders/rasterize/tile_binned/projection_backward.slang`, `sh_backward.slang` and `optimizers/adam.slang`. The reference batch uses immutable parameters for all constituent views and performs one Adam update; the flattened multi-view version must reproduce those gradients and visibility decisions at fixed parameters. Allocate per-view screen data without duplicating long-lived model state.
- Raster and MMA: `shaders/common/execution.slang` and its Python mirror, `tile_binned/forward.slang`, `blend_forward.slang`, `backward_persplat.slang`, `live_buckets.slang`. Add a capability-tested alternate rasterizer with subgroup size and precision specialization. Prove the reduction on fixed synthetic gradient blocks using the 16×8×16 cooperative matrix shape before integration into the tile loop. Test against the current checkpoint path with hard-opacity, saturated and partially covered pixels.
- Fused updates and quantization: `shaders/optimizers/adam.slang`, `common/adam_precision.slang`, `primitives/gaussian/sh.slang`, `densify/sh_carry.slang`, `scatter_compact.slang`, `morton_sort.slang` and reflection-based allocation. Begin with fused SH updates using the current storage precision, then extend to geometry and low-bit shared-exponent blocks. Validate boundaries at 31/32/33 splats, split families, compaction, Morton permutation and standard PLY round-trip.

## Experiment log

Initial exploration (existing PERF-GS, RTX 4060 Laptop, Bicycle): Balanced 3,000 steps, 60.11 s (profiled), 25.109 dB. A shortened 1,000-step recipe took 21.22 s / 23.644 dB with streaming and 16.69 s / 23.646 dB with GPU image/structure cache. The GPU advertised cooperative matrix support and a Slang Vulkan 16×8×16 FP16-to-FP32 matrix test produced the expected result. The shortened recipe alone needs better convergence.

### Phase 1 and phase 2 implementation status

Implemented as opt-in switches: compact binning (`--compact-box-mult`, `--compact-box-until`), fused SSIM (`--ssim-window 3`), exact per-splat pair emission (`--bin-emit-mode splat`) and optimizer-guided pruning (`--optimizer-prune-fraction`). Pruning sorts scores using the existing GPU depth-sort scratch, protects selected parents, and tracks opacity moment age in the optional Adam layout. The number of actually pruned Gaussians is logged on every structure tick. The baseline uses the existing Balanced settings.

First unprofiled 3,000-step ablation (RTX 4060 Laptop, seed 42, streaming, evaluated with complete footprints). Single runs are noisy because mobile GPU power and clock frequencies vary during the sweep; the isolated GPU-timestamp comparison below is the kernel-level measurement.

| Variant | Bicycle time (s) | Bicycle PSNR / SSIM | Truck time (s) | Truck PSNR / SSIM |
|---|---:|---|---:|---|
| Balanced control | 57.99 | 25.107 / 0.7547 | 73.45 | 25.449 / 0.8677 |
| 3×3 fused SSIM | 64.70 | 25.101 / 0.7509 | 73.62 | 25.424 / 0.8665 |
| Compact 0.5 until 1,600 | 60.45 | 25.081 / 0.7534 | 67.56 | 25.437 / 0.8679 |
| Fisher prune 25% + per-splat emit | 58.38 | 25.038 / 0.7463 | — | — |
| Combined: SSIM3 + compact 0.25 until 1,600 + per-splat emit + Fisher 10% | 48.90 | 25.071 / 0.7467 | 59.68 | 25.431 / 0.8664 |
| Combined, SSIM weight 0.65 | 51.22 | 24.908 / 0.7509 | 60.31 | 25.446 / 0.8712 |
| Combined, Fisher pruning disabled | 52.91 | 25.077 / 0.7476 | 61.12 | 25.422 / 0.8666 |
| Combined with full SSIM restored at 1,601, Fisher disabled | 50.83 | 25.069 / 0.7499 | — | — |

Raw per-run metrics: `outputs/instantgs_phase1/results.jsonl`, `outputs/train/instantgs_p2_bicycle_prune25_emit/run_report.json`, `outputs/instantgs_ablation/combined_p2_20261223_160413_261866/results.csv`. Compact 0.5 reduced peak pairs on Bicycle from 6.17M to 5.68M and on Truck from 7.54M to 6.08M. Fisher pruning at 25% still permits existing densification to refill the capacity; the Bicycle result favors a smaller pruning fraction and motivates selective child creation. The first combined run improved loop time by 15.7% (Bicycle) and 18.8% (Truck); PSNR losses were 0.036 and 0.018 dB respectively. Bicycle SSIM lost 0.0080, above the proposed 0.005 tolerance, motivating a loss-weight ablation.

Increasing the training SSIM weight to 0.65 recovered Truck quality (within 0.003 dB PSNR of the control and +0.0034 SSIM) at 17.9% lower wall time. It trades PSNR for SSIM on Bicycle. Disabling Fisher pruning did not recover most of the Bicycle SSIM gap. The next refinement test restores both complete binning coverage and the 11×11 SSIM objective at step 1,601. Raw follow-up results: `outputs/instantgs_ablation/combined_ssim65_20261223_160658_461175/results.csv` and `outputs/instantgs_ablation/combined_no_prune_20261223_160938_856113/results.csv`.

Restoring full SSIM at step 1,601 brings Bicycle within both proposed quality tolerances (−0.038 dB, −0.0048 SSIM) with 12.3% lower loop time. Its setup took 6.38 s; the reported process wall time including evaluation was 69.14 s. This and the selected Truck setting are the current development references, pending repeated runs and a full-dataset sweep. Both use full-footprint test rendering, and neither encountered pair overflow.

```powershell
.\.venv\Scripts\python.exe scripts/running/instantgs_ablation.py --name bicycle_refinement --scenes bicycle -- --ssim-window 3 --ssim-window-until 1600 --compact-box-mult 0.25 --compact-box-until 1600 --bin-emit-mode splat
.\.venv\Scripts\python.exe scripts/running/instantgs_ablation.py --name truck_quality --scenes truck --truck D:/truck -- --ssim-window 3 --lambda-ssim 0.65 --compact-box-mult 0.25 --compact-box-until 1600 --bin-emit-mode splat --optimizer-prune-fraction 0.1
```

Final refinement results: `outputs/instantgs_ablation/combined_refinement_20261223_161339_925977/results.csv`. The next algorithmic checkpoint is selective child creation before progressive resolution and batching. Retaining fewer Gaussians through the end of growth is particularly important: in the first combined Bicycle run Fisher removed 415,643 candidates across structure ticks, yet the subsequent growth refilled the population to 2.48M.

Fixed-model kernel comparison on four training cameras from the 2.46M-splat Bicycle reconstruction. First cold dispatch of each emission variant excluded from full-coverage time calculations (both showed a roughly 100 ms driver/warmup stall). All other samples are retained; use `fixed_model_kernel_bench.json` in the same run folder for raw timestamps.

| Binning multiplier | Mean tile pairs | Per-pair emit (ms) | Per-splat emit (ms) | Forward, per-pair (ms) |
|---|---:|---:|---:|---:|
| 1.0 | 3,244,828 | 0.762 | 0.707 | 6.676 |
| 0.5 | 2,088,576 | 0.458 | 0.404 | 5.320 |
| 0.25 | 1,430,216 | 0.306 | 0.249 | 4.597 |

The paired fixed-model loss measurement gives 1.159 ms for SSIM 11×11 and 0.311 ms for fused 3×3, a 3.73× improvement in this stage. The fused path additionally avoids allocating three RGBA32F intermediate textures (48 bytes per pixel). Training-loop speed is affected by the rest of the pipeline and the resulting population, so the loss-kernel measurement must not be interpreted as the total training speedup.

Checkpoint tests: gradient reference at window 3 and 11, non-square images, L1/L2/alpha terms and STBN mask; switching the SSIM window during a run; allocation estimates; compact-count/emit agreement and full-footprint evaluation; exact alternate emission including a capped pair buffer; Fisher scoring, eligibility, age correction, compaction, opacity reset and BF16/FP32 storage. Targeted suites passed on Vulkan and D3D12 (165 passed, 1 Linux-only test skipped in the first larger subset; 111 passed in the logging/alpha/mask subset; 113 passed in the final CLI/configuration/loss/refinement subset). Ruff and `git diff --check` also pass. LPIPS was unavailable in the local environment, so perceptual scoring remains part of the larger benchmark checkpoint.
