[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# Silicon Atlas

**統合ゼロスピル・インライン PTX マイクロアーキテクチャ計測スイートおよび 40-GPU 実測コーパス（`sm_70` Volta ～ `sm_120a` Blackwell）**

- **アーカイブデータセット DOI**：[`10.5281/zenodo.25703539`](https://doi.org/10.5281/zenodo.25703539)
- **Hugging Face コーパス**：https://huggingface.co/datasets/karwin7664/nvidia-silicon-atlas-40gpu
- **JOSS 論文原稿**：[paper/paper.md](paper/paper.md) · [paper/paper.bib](paper/paper.bib)
- **ライセンス**：ソースコード（`*.cu`、`*.py`）は **MIT License**、計測データコーパス（`*.csv`、`*.json`、`*.jsonl`）は **CC-BY-4.0**（[LICENSE](LICENSE)）

---

## 1. 概要

`Silicon Atlas` は、**40 種類の NVIDIA GPU SKU**、**9 つの SM アーキテクチャ**（`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_90a`、`sm_100a`、`sm_103a`、`sm_120a`）、**18 種類のシリコンダイ**、および全 3 階層（**データセンター 12 種**、**ワークステーション / RTX PRO 9 種**、**コンシューマー GeForce 19 種**）を網羅する自己完結型 C++/CUDA インライン PTX マイクロベンチマークスイートと実測コーパスです。

すべての計測は、`nvidia-smi` による TDP/電力上限、アイドル状態、ハードウェア/ソフトウェアのスロットルフラグ 0 件、PCIe リンク世代・レーン幅、および 512 MiB ピン留め PCIe/VRAM 転送プローブを確認する**必須 5 秒ハードウェア健全性ゲート**を通過したうえで実行されます。

## 2. コーパスで実測検証された主要アーキテクチャ不変量

| アーキテクチャ不変量 | 実シリコン計測値（`data/silicon_atlas_40gpu_summary.csv`） |
|---|---|
| **コンシューマー Blackwell（`sm_120a`）での無制限 `MXFP8` 実行** | GeForce RTX 50 シリーズ全 6 SKU で通常の `FP8`（FP32 累積）は `0.50×`（`1,022–1,023 FLOPs/cycle/SM`）に制限される一方、ブロックスケール `MXFP8`（`blk32 UE8M0`、FP32 累積）は制限なく `2,044–2,047 FLOPs/cycle/SM` で実行（`1.96×–2.00×` 高速化；例：`RTX 5090`: `413.34 → 822.22 TFLOPS`、`RTX 5080`: `244.52 → 480.28 TFLOPS`） |
| **ワークステーション Blackwell（`sm_120a`）の同等性** | RTX PRO Blackwell 全 4 SKU が通常 `FP8`・`MXFP8` ともにフルスピードの `2,042–2,047 FLOPs/cycle/SM` を達成 |
| **`MUFU.EX2` 不変上限と `B300` の倍増** | 40 GPU 中 39 種（`sm_70`–`sm_100a`、`sm_120a`）は `15.65–15.98 ops/cycle/SM` で一定であり、`B300`（`sm_103a`）のみ `31.92 ops/cycle/SM` へ倍増 |
| **メモリ階層および `TMA` の極値** | 近接 L2 ピーク帯域は最大 `39.82 TB/s`（`RTX PRO 6000 Blackwell`）、コールド DRAM ポインタチェイシング遅延は最小 `192.0 ns`（`RTX 6000 Ada`）、`B200`/`B300` で `TMA Reduce-Add` は通常 `TMA Store` の `96.5%–96.9%` を維持 |

## 3. リポジトリ構成

```text
├── paper/
│   ├── paper.md                           # JOSS 査読論文原稿
│   └── paper.bib                          # BibTeX 参考文献
├── src/
│   ├── multi_arch_atlas.cu                # 統合インライン PTX プローブスイート (sm_70–sm_120a)
│   ├── b200_atlas.cu                      # Blackwell データセンター (sm_100a/sm_103a) Part 1
│   ├── b200_atlas_p2.cu                   # Blackwell データセンター Part 2 (TMA/EX2/オーバーラップ)
│   └── b200_atlas_p3.cu                   # Blackwell データセンター Part 3 (MXFP/NVFP4/CLC)
├── data/
│   ├── silicon_atlas_40gpu_summary.csv    # 正規化 40-GPU サマリー表
│   ├── silicon_atlas_40gpu.jsonl          # 行区切り JSONL レコード
│   └── silicon_atlas_40gpu_clean.json     # メタデータ除去済み 40-GPU 全コーパス
├── scripts/
│   └── build_dataset_bundle.py            # メタデータ除去・バンドル生成スクリプト
├── tests/
│   └── test_silicon_atlas.py              # 自動 CPU 専用コーパス・不変量検証スイート
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

## 4. クイックスタートと検証

### 自動 CPU 専用検証スイート（GPU 不要）
```bash
python -m unittest discover -s tests -v
```

### NVIDIA GPU でのインライン PTX CUDA プローブのコンパイル
```bash
# sm_89 (Ada)、sm_90a (Hopper)、または sm_120a (Blackwell) の例
nvcc -O3 -std=c++17 -arch=sm_120a --ptxas-options=-v src/multi_arch_atlas.cu -o multi_arch_atlas
./multi_arch_atlas
```

### 生計測データの再バンドルとサニタイズ
```bash
python scripts/build_dataset_bundle.py --db-json data/silicon_atlas_40gpu_clean.json --out-dir ./out_bundle
```

## 5. 引用

研究や性能モデリングで `Silicon Atlas` を使用する場合は、[CITATION.cff](CITATION.cff) および Zenodo DOI `10.5281/zenodo.25703539` を引用してください。
