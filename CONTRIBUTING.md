# Contributing to Silicon Atlas

Thank you for your interest in contributing to **Silicon Atlas**!

## Reporting Issues & Asking Questions
- Open a GitHub Issue describing the GPU SKU (`nvidia-smi -L`), CUDA toolkit version (`nvcc --version`), driver version, and exact probe output or discrepancy.

## Submitting New GPU Measurements
All submitted silicon measurements must satisfy the **Mandatory 5-Second Hardware Integrity Gate**:
1. Confirm `power.limit >= power.default_limit` (no host power capping) and zero active hardware/software slowdown flags (`sw_power_cap`, `hw_slowdown`, `hw_thermal_slowdown`, `hw_power_brake_slowdown`).
2. Confirm idle `utilization.gpu <= 5%` and verify pinned PCIe + HBM/GDDR bandwidth via the 512 MiB micro-probe.
3. Strip all host/rental identifiers using `python scripts/build_dataset_bundle.py`.
4. Ensure `python -m unittest discover -s tests -v` passes with zero errors before opening a Pull Request.

## Code & Documentation Guidelines
- Keep inline-PTX probes zero-spill (`--ptxas-options=-v` showing `0 bytes spill stores, 0 bytes spill loads`).
- Keep documentation synchronized across `README.md`, `README.ko.md`, `README.zh-CN.md`, and `README.ja.md`.
- All contributors agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
