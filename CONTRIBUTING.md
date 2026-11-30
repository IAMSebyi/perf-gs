# Contributing to PERF-GS

Thank you for contributing to PERF-GS.

## 1. Contributor License Agreement (CLA)

Before Electronic Arts can accept a pull request, you must sign the [EA Contributor License Agreement](https://electronicarts.na1.echosign.com/public/esignWidget?wid=CBFCIBAA3AAABLblqZhByHRvZqmltGtliuExmuV-WNzlaJGPhbSRg2ufuPsM3P0QmILZjLpkGslg24-UJtek*).

## 2. Development Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On macOS, follow the MoltenVK setup in [README.md](README.md#quickstart) and install with `pip install -e ".[dev]"`.

## 3. Running Checks

PERF-GS uses a simple three-tier verification workflow:

| Tier | What it checks | Command | Runs in GitHub CI? |
| --- | --- | --- | --- |
| **Lint** | Syntax errors, undefined names, unused imports/vars | `ruff check src tests scripts` | Yes (required) |
| **CPU tests** | Unit tests, CLI/config, COLMAP, UI state, packaging, architecture boundaries, doc links (~580 tests, ~20 s) | `pytest -m "not gpu"` | Yes (required) |
| **GPU tests** | Shaders, forward/backward parity, finite-difference gradients, densification, synthetic convergence | `pytest -m gpu --require-backends=vulkan,d3d12` | Local GPU |
| **Benchmark gate** | Full 9-scene Mip-NeRF 360 speed, PSNR, SSIM, splats, VRAM, and sort overflows vs baseline | `python scripts/running/benchmark_check.py` | Local GPU |

On macOS (where Direct3D 12 is unavailable), pass `--require-backends=vulkan`.

## 4. Benchmark Gate (Required for Backend / Shader / Optimizer PRs)

If your PR modifies `shaders/`, `src/trainer/backend/`, presets, or optimization schedules, run the benchmark gate (default: all 9 Mip-NeRF 360 scenes across `ultrafast`, `balanced`, and `quality`) and paste the Markdown summary into your PR description:

```powershell
# Default — full 9-scene Mip-NeRF 360 against the checked-in CSV for your GPU
# (RTX 4090, RTX 4080, RX 7900 XT, RTX 4050 Laptop):
python scripts/running/benchmark_check.py

# Live same-GPU A/B comparison against master (9 Mip-NeRF 360 scenes, or all 13 across Mip-NeRF 360 + T&T + DB):
python scripts/running/benchmark_check.py --base master
python scripts/running/benchmark_check.py --scenes all --base master

# Faster subset checks during development:
python scripts/running/benchmark_check.py --scenes quick                  # bicycle + kitchen
python scripts/running/benchmark_check.py --scenes stump --presets ultrafast
```

If you are on a GPU without a checked-in CSV in `docs/data/`, use `--base master` or save a baseline before editing (`--save-baseline outputs/benchmarks/base.json`) and pass `--baseline outputs/benchmarks/base.json`.

**Default per-scene regression gates:**

| Metric | Warn | Fail |
| --- | --- | --- |
| Train loop time | > +3% slower | > +6% slower |
| PSNR | < −0.05 dB | < −0.10 dB |
| SSIM | < −0.0015 | < −0.0030 |
| Final splats | > ±5% change | > ±10% change |
| End VRAM | > +64 MiB | > +128 MiB |
| Sort overflows | — | Any > 0 |

Intentional quality/speed trade-offs are fine — explain them in the PR description alongside the table. Before a release or when updating published tables, run the full Graphdeco RGB8 + Quality+ protocol in [docs/benchmark-rtx4090.md](docs/benchmark-rtx4090.md).

## 5. Code Structure Guidelines

Keep changes modular and respect the architecture boundaries enforced by [tests/test_architecture_boundaries.py](tests/test_architecture_boundaries.py):

- `src/trainer/config/`, `data/`, and `common/` are shared layers and must not import `frontend` or `backend`.
- `src/trainer/backend/` must never import `trainer.frontend`.
- Compute passes inherit from `ComputePass` and declare their shader entry points in `KERNELS`.
- Keep changes focused — one logical change per PR.
