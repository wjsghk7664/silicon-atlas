[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# Silicon Atlas

**统一零溢出内联 PTX 微架构表征套件与 40-GPU 实测语料库（`sm_70` Volta 至 `sm_120a` Blackwell）**

- **归档数据集 DOI**：[`10.5281/zenodo.25703539`](https://doi.org/10.5281/zenodo.25703539)
- **Hugging Face 数据集**：https://huggingface.co/datasets/karwin7664/nvidia-silicon-atlas-40gpu
- **JOSS 论文手稿**：[paper/paper.md](paper/paper.md) · [paper/paper.bib](paper/paper.bib)
- **许可证**：源代码（`*.cu`、`*.py`）采用 **MIT License**；实测数据语料库（`*.csv`、`*.json`、`*.jsonl`）采用 **CC-BY-4.0**（[LICENSE](LICENSE)）

---

## 1. 概述

`Silicon Atlas` 是一套自包含的 C++/CUDA 内联 PTX 微基准测试套件及经过硬件完整性验证的实测语料库，覆盖 **40 款 NVIDIA GPU SKU**、**9 代 SM 架构**（`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_90a`、`sm_100a`、`sm_103a`、`sm_120a`）、**18 颗芯片裸片**以及全部三个产品层级（**12 款数据中心**、**9 款工作站 / RTX PRO**、**19 款消费级 GeForce** GPU）。

每次测量前均强制执行 **5 秒硬件健康门控**，校验 `nvidia-smi` TDP/功耗上限、空闲状态、零硬件/软件降频标志、PCIe 链路代数与通道宽度，以及 512 MiB 锁页内存 PCIe/显存传输探针。

## 2. 语料库实测验证的核心架构不变量

| 架构不变量 | 真实芯片测量值（`data/silicon_atlas_40gpu_summary.csv`） |
|---|---|
| **消费级 Blackwell（`sm_120a`）无节流 `MXFP8` 执行** | 全部 6 款 GeForce RTX 50 系列 SKU 的普通 `FP8`（FP32 累加）被节流至 `0.50×`（`1,022–1,023 FLOPs/cycle/SM`），而分块缩放 `MXFP8`（`blk32 UE8M0`，FP32 累加）以满速 `2,044–2,047 FLOPs/cycle/SM` 无节流运行（实测 `1.96×–2.00×` 加速；如 `RTX 5090`: `413.34 → 822.22 TFLOPS`，`RTX 5080`: `244.52 → 480.28 TFLOPS`） |
| **工作站 Blackwell（`sm_120a`）对等性** | 全部 4 款 RTX PRO Blackwell SKU 在普通 `FP8` 与 `MXFP8` 上均达到满速 `2,042–2,047 FLOPs/cycle/SM` |
| **`MUFU.EX2` 不变上限与 `B300` 翻倍** | 40 款 GPU 中的 39 款（`sm_70`–`sm_100a`、`sm_120a`）稳定在 `15.65–15.98 ops/cycle/SM`；唯独 `B300`（`sm_103a`）翻倍至 `31.92 ops/cycle/SM` |
| **存储层次与 `TMA` 极值** | 近端 L2 峰值带宽达 `39.82 TB/s`（`RTX PRO 6000 Blackwell`）；冷 DRAM 指针追踪延迟低至 `192.0 ns`（`RTX 6000 Ada`）；`B200`/`B300` 上 `TMA Reduce-Add` 维持普通 `TMA Store` 的 `96.5%–96.9%` |

## 3. 仓库结构

```text
├── paper/
│   ├── paper.md                           # JOSS 期刊论文手稿
│   └── paper.bib                          # BibTeX 参考文献
├── src/
│   ├── multi_arch_atlas.cu                # 统一内联 PTX 探针套件 (sm_70–sm_120a)
│   ├── b200_atlas.cu                      # Blackwell 数据中心 (sm_100a/sm_103a) Part 1
│   ├── b200_atlas_p2.cu                   # Blackwell 数据中心 Part 2 (TMA/EX2/并行重叠)
│   └── b200_atlas_p3.cu                   # Blackwell 数据中心 Part 3 (MXFP/NVFP4/CLC)
├── data/
│   ├── silicon_atlas_40gpu_summary.csv    # 归一化 40-GPU 汇总表
│   ├── silicon_atlas_40gpu.jsonl          # 逐行 JSONL 记录
│   └── silicon_atlas_40gpu_clean.json     # 已脱敏的完整 40-GPU 实测语料库
├── scripts/
│   └── build_dataset_bundle.py            # 元数据脱敏与语料库打包脚本
├── tests/
│   └── test_silicon_atlas.py              # 自动化纯 CPU 语料库与不变量验证套件
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

## 4. 快速开始与验证

### 自动化纯 CPU 验证套件（无需 GPU）
```bash
python -m unittest discover -s tests -v
```

### 在 NVIDIA GPU 上编译内联 PTX CUDA 探针
```bash
# 以 sm_89 (Ada)、sm_90a (Hopper) 或 sm_120a (Blackwell) 为例
nvcc -O3 -std=c++17 -arch=sm_120a --ptxas-options=-v src/multi_arch_atlas.cu -o multi_arch_atlas
./multi_arch_atlas
```

### 重新打包并脱敏原始测量数据
```bash
python scripts/build_dataset_bundle.py --db-json data/silicon_atlas_40gpu_clean.json --out-dir ./out_bundle
```

## 5. 引用

如在研究或性能建模中使用 `Silicon Atlas`，请引用 [CITATION.cff](CITATION.cff) 与 Zenodo DOI `10.5281/zenodo.25703539`。
