## Summary

<!-- What does this PR change and why? -->

## Verification

- [ ] EA Contributor License Agreement (CLA) signed
- [ ] `ruff check src tests scripts` passes
- [ ] `pytest -m "not gpu"` passes
- [ ] GPU tests run locally (required for changes to `shaders/` or `src/trainer/backend/`):
  - OS / GPU / backend(s): <!-- e.g. Windows 11, RTX 4090, Vulkan + D3D12 -->
  - Command: `pytest -m gpu --require-backends=vulkan,d3d12`

## Benchmark Impact (if touching training speed, quality, memory, or shaders)

<!-- Paste output from `python scripts/running/benchmark_check.py` or `--base master`, or write N/A. -->
