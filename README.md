[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# Silicon Atlas

**Unified Zero-Spill Inline-PTX Microarchitectural Characterization Suite and 40-GPU Empirical Corpus (`sm_70` Volta to `sm_120a` Blackwell)**

- **Archival Dataset DOI**: [`10.5281/zenodo.25703539`](https://doi.org/10.5281/zenodo.25703539)
- **Hugging Face Corpus**: https://huggingface.co/datasets/karwin7664/nvidia-silicon-atlas-40gpu
- **JOSS Manuscript**: [paper/paper.md](paper/paper.md) · [paper/paper.bib](paper/paper.bib)
- **Licenses**: Code (`*.cu`, `*.py`) under **MIT License**; Measurement Corpus (`*.csv`, `*.json`, `*.jsonl`) under **CC-BY-4.0** ([LICENSE](LICENSE))

---

## 1. Overview

`Silicon Atlas` provides a self-contained C++/CUDA inline-PTX microbenchmarking suite and an empirical, hardware-validated measurement corpus spanning **40 NVIDIA GPU SKUs**, **9 SM architectures** (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), **18 silicon dies**, and all three tiers (**12 Datacenter**, **9 Workstation / RTX PRO**, and **19 Consumer GeForce** GPUs).

Every measurement is preceded by a mandatory **5-second hardware integrity gate** verifying `nvidia-smi` TDP/power limits, idle state, zero active hardware/software slowdown flags, PCIe link generation/width, and a 512 MiB pinned PCIe/VRAM transfer probe.

## 2. Key Empirical Invariants Verified in the Corpus

| Architectural Invariant | Real-Silicon Measurement (`data/silicon_atlas_40gpu_summary.csv`) |
|---|---|
| **Unthrottled `MXFP8` on Consumer Blackwell (`sm_120a`)** | All 6 GeForce RTX 50-series SKUs throttle plain `FP8` (FP32-acc) to `0.50×` (`1,022–1,023 FLOPs/cycle/SM`), while block-scaled `MXFP8` (`blk32 UE8M0`, FP32-acc) executes unthrottled at `2,044–2,047 FLOPs/cycle/SM` (`1.96×–2.00×` speedup; e.g., `RTX 5090`: `413.34 → 822.22 TFLOPS`, `RTX 5080`: `244.52 → 480.28 TFLOPS`) |
| **Workstation Blackwell (`sm_120a`) Parity** | All 4 RTX PRO Blackwell SKUs execute both plain `FP8` and `MXFP8` at full `2,042–2,047 FLOPs/cycle/SM` |
| **Invariant `MUFU.EX2` & `B300` Doubling** | 39/40 GPUs (`sm_70`–`sm_100a`, `sm_120a`) measure `15.65–15.98 ops/cycle/SM`; `B300` (`sm_103a`) doubles to `31.92 ops/cycle/SM` |
| **Memory Hierarchy & `TMA` Extremes** | Near-L2 peak up to `39.82 TB/s` (`RTX PRO 6000 Blackwell`); cold DRAM pointer-chasing latency down to `192.0 ns` (`RTX 6000 Ada`); `TMA Reduce-Add` sustains `96.5%–96.9%` of plain `TMA Store` on `B200`/`B300` |

## 3. Repository Structure

```text
├── paper/
│   ├── paper.md                           # JOSS manuscript
│   └── paper.bib                          # BibTeX references
├── src/
│   ├── multi_arch_atlas.cu                # Unified inline-PTX probe suite (sm_70–sm_120a)
│   ├── b200_atlas.cu                      # Blackwell datacenter (sm_100a/sm_103a) Part 1
│   ├── b200_atlas_p2.cu                   # Blackwell datacenter Part 2 (TMA/EX2/overlap)
│   └── b200_atlas_p3.cu                   # Blackwell datacenter Part 3 (MXFP/NVFP4/CLC)
├── data/
│   ├── silicon_atlas_40gpu_summary.csv    # Normalized 40-GPU tabular summary
│   ├── silicon_atlas_40gpu.jsonl          # Line-delimited JSON records
│   └── silicon_atlas_40gpu_clean.json     # Full sanitized 40-GPU measurement corpus
├── scripts/
│   └── build_dataset_bundle.py            # Metadata sanitizer & corpus bundler
├── tests/
│   └── test_silicon_atlas.py              # Automated CPU-only corpus & invariant verification
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

## 4. Quick Start & Verification

### Automated CPU-Only Verification Suite (No GPU Required)
```bash
python -m unittest discover -s tests -v
```

### Compiling the Inline-PTX CUDA Probe on an NVIDIA GPU
```bash
# Example for sm_89 (Ada), sm_90a (Hopper), or sm_120a (Blackwell)
nvcc -O3 -std=c++17 -arch=sm_120a --ptxas-options=-v src/multi_arch_atlas.cu -o multi_arch_atlas
./multi_arch_atlas
```

### Re-Bundling & Sanitizing Raw Measurements
```bash
python scripts/build_dataset_bundle.py --db-json data/silicon_atlas_40gpu_clean.json --out-dir ./out_bundle
```

## 5. Citation

If you use `Silicon Atlas` in research or performance modeling, please cite [CITATION.cff](CITATION.cff) / Zenodo DOI `10.5281/zenodo.25703539`.
