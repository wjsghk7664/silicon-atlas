---
title: 'Silicon Atlas: A Unified Inline-PTX Microarchitectural Characterization Suite and 40-GPU Empirical Corpus from Volta to Blackwell'
tags:
  - CUDA
  - PTX
  - GPU microarchitecture
  - roofline modeling
  - hardware benchmarking
  - scientific computing
authors:
  - name: Yooho Song
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, Seoul, South Korea
    index: 1
date: 31 December 2026
bibliography: paper.bib
---

# Summary

`Silicon Atlas` is an open-source C++/CUDA inline-PTX microbenchmarking suite and hardware-validated empirical measurement corpus designed for reproducible GPU architectural characterization across five generations of NVIDIA hardware (`sm_70` Volta through `sm_100a`/`sm_103a`/`sm_120a` Blackwell) [@song2026siliconatlas]. Rather than relying on marketing peak ratings or synthetic roofline approximations, the software executes zero-spill inline-PTX instruction probes after a mandatory five-second hardware health gate (`nvidia-smi` power/throttle/PCIe verification plus a 512 MiB pinned PCIe and device-memory transfer probe). The accompanying public dataset records unified, real-silicon measurements for 40 distinct NVIDIA GPU SKUs spanning nine streaming multiprocessor (SM) architectures, 18 silicon dies, and all three hardware tiers (12 Datacenter, 9 Workstation / RTX PRO, and 19 Consumer GeForce GPUs), released under MIT (code) and CC-BY-4.0 (data) licenses.

# Statement of Need

Modern scientific computing, high-performance linear algebra, and quantized neural-network inference depend on low-level hardware parameters that vendor architecture whitepapers and datasheets routinely omit, aggregate, or leave under-specified [@williams2009roofline; @nvidia2025ptx]. Key design choices—such as selecting FP8 versus block-scaled MXFP8 or NVFP4 Tensor Core instructions, sizing tile partitions around L2 cache sub-partition cliffs, balancing concurrent special-function (`MUFU.EX2`) softmax execution against Tensor Core matrix-multiply throughput, opting into dynamic shared memory caps, and choosing between Tensor Memory Accelerator (`TMA`) atomic reductions and hardware Cluster Launch Control (`CLC`) dynamic scheduling—cannot be deduced reliably from headline TFLOPS or peak memory bandwidth numbers alone.

Furthermore, researchers benchmarking across heterogeneous datacenter, workstation, and cloud-rented GPUs face silent experimental confounders: power-capped hosts, active thermal or software clock throttling, degraded PCIe link widths, and modified consumer SKUs. `Silicon Atlas` addresses both gaps by bundling a deterministic pre-measurement hardware integrity gate with self-contained, single-binary inline-PTX probes that directly expose clock-invariant per-SM-per-cycle instruction throughput, memory hierarchy cliffs, pointer-chasing latency, and asynchronous hardware mover efficiency in machine-readable JSON and CSV formats.

# State of the Field

Traditional GPU performance modeling relies either on published vendor peak specifications—which frequently mask SKU-specific Tensor Core rate limiters, two-tier L2 crossbar cliffs, and instruction overlap ceilings—or on fragmented, architecture-specific microbenchmark scripts written for a single GPU generation. When a research workflow spans older Volta and Ampere nodes alongside Hopper (`sm_90a`) and Blackwell (`sm_100a`/`sm_103a`/`sm_120a`) accelerators, assembling comparable measurements typically requires maintaining incompatible benchmark harnesses with mismatched warmup policies, register-spill behavior, or clock-frequency assumptions.

`Silicon Atlas` fills this methodological gap by providing a unified, single-corpus measurement protocol across `sm_70` through `sm_120a`, normalizing Tensor Core and special-function throughput to clock-invariant `FLOPs/cycle/SM` and `ops/cycle/SM` metrics alongside wall-clock `TFLOPS` and `GB/s`. By enforcing an automated five-second hardware health check prior to every measurement and sanitizing all raw probe outputs into an archival Zenodo and Hugging Face corpus, `Silicon Atlas` enables reproducible roofline calibration without requiring every researcher to rent or physically own all 40 GPU models.

# Software Design

`Silicon Atlas` is organized into three modular layers engineered for deterministic, zero-dependency execution on Linux and Windows CUDA environments:

1. **Mandatory 5-Second Hardware Health Gate**: Before executing any microarchitectural probe, the harness queries `nvidia-smi` for power limits, idle power draw, GPU utilization, active hardware/software slowdown flags, and PCIe link generation/width, followed by a 512 MiB pinned host-to-device, device-to-host, and device-to-device bandwidth verification. Hosts failing TDP, throttle, or bandwidth invariants are rejected immediately to preserve corpus integrity.
2. **Unified Zero-Spill Inline-PTX Microbenchmark Suite (`multi_arch_atlas.cu`, `b200_atlas*.cu`)**:
   - **Tensor Core Fuse Matrix**: Measures clock-invariant `FLOPs/cycle/SM` across `FP16`, `BF16`, `TF32`, `INT8`, `INT4`, `FP8`, `FP6`, `MXFP8`, `NVFP4`, and `MXFP4` MMA/WGMMA/`tcgen05` instructions, compiling architecture-appropriate PTX targets while verifying zero local-memory register spills.
   - **Memory Hierarchy & Latency Probes**: Sweeps working-set footprints from L1/shared memory through near-L2 and crossbar-L2 partitions out to cold DRAM, pairing streaming bandwidth measurements with dependent pointer-chasing latency probes (`ns`) and dynamic shared-memory opt-in capacity verification (`99 KiB` on `sm_86`/`sm_89`/`sm_120a` versus `227 KiB` on `sm_90a`/`sm_100a`/`sm_103a`).
   - **Special-Function & Concurrent Overlap Probes**: Characterizes `MUFU.EX2` exponential throughput in isolation and concurrently alongside active Tensor Core pipelines, capturing the transition from warp-MMA architectures (`sm_86`/`sm_89`/`sm_120a`) to Hopper `WGMMA` (`sm_90a`) and Blackwell Tensor Memory (`TMEM`, `sm_100a`).
   - **Asynchronous Data-Movement & Scheduling Probes**: Quantifies `TMA Reduce-Add` efficiency relative to plain `TMA Store` on `sm_90a`/`sm_100a`/`sm_103a`/`sm_120a`, and benchmarks hardware `Cluster Launch Control` (`CLC`) dynamic tile stealing against global `atomicAdd` on `sm_103a`.
3. **Structured Archival Pipeline (`build_dataset_bundle.py`)**: Sanitizes raw JSON outputs of host/rental metadata and exports a normalized tabular CSV (`silicon_atlas_40gpu_summary.csv`), line-delimited JSONL (`silicon_atlas_40gpu.jsonl`), consolidated JSON, and reproducible `CITATION.cff` metadata.

# Research Impact Statement

Using `Silicon Atlas`, we constructed and openly archived a 40-GPU real-silicon characterization corpus on Zenodo (`10.5281/zenodo.25703539`) and Hugging Face [@song2026siliconatlas]. The measurements establish several concrete architectural findings directly relevant to kernel authors, compiler engineers, and ML systems researchers:

- **Unthrottled `MXFP8` Execution on Consumer Blackwell (`sm_120a`)**: Executing the byte-identical `sm_120a` binary, Workstation RTX PRO SKUs execute plain `FP8` (FP32-accumulated), `FP6` (FP32-accumulated), and block-scaled `MXFP8` at full `2,042 FLOPs/cycle/SM`, whereas all six GeForce RTX 50-series GPUs (`RTX 5090` through `RTX 5060`) throttle plain `FP8`/`FP6` to `0.50x` (`1,023 FLOPs/cycle/SM`). However, block-scaled `MXFP8` (`blk32 UE8M0`, still accumulating in FP32) executes completely unthrottled at `2,044 FLOPs/cycle/SM` across every GeForce 50-series SKU, yielding a verified `1.96x`–`2.00x` speedup (e.g., `413.3` to `822.2 TFLOPS` on `RTX 5090` and `244.5` to `480.3 TFLOPS` on `RTX 5080`) when using unit scale `0x7F7F7F7F`.
- **Invariant `MUFU.EX2` Ceiling and `B300` Doubling**: Across 39 of 40 GPUs spanning Volta through Blackwell `B200` and `RTX 5090`, `MUFU.EX2` throughput remains invariant at `15.7`–`16.0 ops/cycle/SM`, doubling exclusively on `B300` (`sm_103a`) to `31.92 ops/cycle/SM`. Concurrent `EX2 + Tensor Core` overlap reaches `98.2%` / `99.9%` on `B200` (`TMEM`) versus approximately `69%` / `69%` on `H100`/`H200` (`WGMMA`).
- **Memory Cliffs, `TMA`, and `CLC` Scaling**: The corpus documents near-L2 peak bandwidth up to `39.82 TB/s` (`RTX PRO 6000`), cold DRAM pointer-chasing latency down to `192.0 ns` (`RTX 6000 Ada`), `TMA Reduce-Add` sustaining `96.5%`–`96.9%` of plain `TMA Store` on `B200`/`B300` (`80.5%`–`87.3%` on `sm_90a`/`sm_120a`), and `B300` hardware `CLC` achieving `1.44x` faster dynamic tile stealing than global `atomicAdd`.

These machine-readable hardware invariants directly inform roofline performance models, automated kernel autotuners, and cluster capacity estimators across heterogeneous GPU deployments.

# AI usage disclosure

Generative AI coding and writing assistants were used during software packaging, Python test scaffolding, documentation translation (Korean, Simplified Chinese, and Japanese), and editorial copy-editing of this manuscript. All inline-PTX CUDA microbenchmark kernels, five-second hardware health gates, real-silicon measurements across all 40 GPUs, mathematical derivations, and automated corpus verification checks were directly authored, executed on physical NVIDIA hardware, and independently verified by the human author, who takes full responsibility for all code, measurements, and scientific claims.

# Acknowledgements

The author thanks the open-source CUDA and systems research community for foundational roofline methodology and hardware telemetry tooling. This work was self-funded by the author with no external commercial sponsor involvement or conflicts of interest.

# References
