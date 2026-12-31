[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# Silicon Atlas

**통합 제로-스필 인라인 PTX 마이크로아키텍처 계측 스위트 및 40-GPU 실측 코퍼스 (`sm_70` Volta ~ `sm_120a` Blackwell)**

- **아카이브 데이터셋 DOI**: [`10.5281/zenodo.25703539`](https://doi.org/10.5281/zenodo.25703539)
- **Hugging Face 코퍼스**: https://huggingface.co/datasets/karwin7664/nvidia-silicon-atlas-40gpu
- **JOSS 논문 원고**: [paper/paper.md](paper/paper.md) · [paper/paper.bib](paper/paper.bib)
- **라이선스**: 소스 코드(`*.cu`, `*.py`)는 **MIT License**, 실측 데이터 코퍼스(`*.csv`, `*.json`, `*.jsonl`)는 **CC-BY-4.0** ([LICENSE](LICENSE))

---

## 1. 개요

`Silicon Atlas`는 **40종 NVIDIA GPU SKU**, **9개 SM 아키텍처**(`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), **18개 실리콘 다이**, 그리고 3개 하드웨어 티어(**데이터센터 12종**, **워크스테이션/RTX PRO 9종**, **컨슈머 GeForce 19종**) 전 범위를 포괄하는 독립 실행형 C++/CUDA 인라인 PTX 마이크로벤치마크 스위트 및 실측 데이터 코퍼스입니다.

모든 계측 전에는 `nvidia-smi` TDP/전력 제한, 유휴 상태, 하드웨어/소프트웨어 스로틀 플래그 0건, PCIe 링크 세대·폭, 512 MiB 고정 메모리(pinned) PCIe/VRAM 대역폭을 검증하는 **필수 5초 하드웨어 건전성 게이트**를 통과합니다.

## 2. 코퍼스에서 실측 검증된 핵심 아키텍처 불변식

| 아키텍처 불변식 | 실제 실리콘 계측치 (`data/silicon_atlas_40gpu_summary.csv`) |
|---|---|
| **컨슈머 Blackwell(`sm_120a`) 무제한 `MXFP8` 실행** | GeForce RTX 50 시리즈 6종 모두 일반 `FP8`(FP32 누적)은 `0.50×`(`1,022–1,023 FLOPs/cycle/SM`)로 제한되나, 블록 스케일 `MXFP8`(`blk32 UE8M0`, FP32 누적)은 제한 없이 `2,044–2,047 FLOPs/cycle/SM`로 실행(`1.96×–2.00×` 가속; 예: `RTX 5090`: `413.34 → 822.22 TFLOPS`, `RTX 5080`: `244.52 → 480.28 TFLOPS`) |
| **워크스테이션 Blackwell(`sm_120a`) 동등성** | RTX PRO Blackwell 4종 모두 일반 `FP8`과 `MXFP8` 양쪽에서 `2,042–2,047 FLOPs/cycle/SM` 풀스피드 달성 |
| **`MUFU.EX2` 불변 상한 및 `B300` 2배 확장** | 40종 중 39종(`sm_70`–`sm_100a`, `sm_120a`)은 `15.65–15.98 ops/cycle/SM`으로 일정하며, `B300`(`sm_103a`)만 단독으로 `31.92 ops/cycle/SM`으로 2배 확장 |
| **메모리 계층 및 `TMA` 극값** | 근접 L2 피크 최대 `39.82 TB/s`(`RTX PRO 6000 Blackwell`), 콜드 DRAM 포인터 체이싱 지연 최저 `192.0 ns`(`RTX 6000 Ada`), `B200`/`B300`에서 `TMA Reduce-Add`가 일반 `TMA Store` 대비 `96.5%–96.9%` 유지 |

## 3. 저장소 구조

```text
├── paper/
│   ├── paper.md                           # JOSS 저널 논문 원고
│   └── paper.bib                          # BibTeX 참고문헌
├── src/
│   ├── multi_arch_atlas.cu                # 통합 인라인 PTX 프로브 스위트 (sm_70–sm_120a)
│   ├── b200_atlas.cu                      # Blackwell 데이터센터 (sm_100a/sm_103a) Part 1
│   ├── b200_atlas_p2.cu                   # Blackwell 데이터센터 Part 2 (TMA/EX2/오버랩)
│   └── b200_atlas_p3.cu                   # Blackwell 데이터센터 Part 3 (MXFP/NVFP4/CLC)
├── data/
│   ├── silicon_atlas_40gpu_summary.csv    # 정규화된 40-GPU 요약 표
│   ├── silicon_atlas_40gpu.jsonl          # 라인 단위 JSONL 레코드
│   └── silicon_atlas_40gpu_clean.json     # 메타데이터 정제 완료 40-GPU 전체 코퍼스
├── scripts/
│   └── build_dataset_bundle.py            # 메타데이터 정제 및 번들 생성기
├── tests/
│   └── test_silicon_atlas.py              # 자동화 CPU 전용 코퍼스·불변식 검증 스위트
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

## 4. 빠른 시작 및 검증

### 자동화 CPU 전용 검증 스위트 (GPU 불필요)
```bash
python -m unittest discover -s tests -v
```

### NVIDIA GPU에서 인라인 PTX CUDA 프로브 컴파일
```bash
# sm_89 (Ada), sm_90a (Hopper), 또는 sm_120a (Blackwell) 예시
nvcc -O3 -std=c++17 -arch=sm_120a --ptxas-options=-v src/multi_arch_atlas.cu -o multi_arch_atlas
./multi_arch_atlas
```

### 원시 계측 데이터 재번들링 및 메타데이터 정제
```bash
python scripts/build_dataset_bundle.py --db-json data/silicon_atlas_40gpu_clean.json --out-dir ./out_bundle
```

## 5. 인용

연구 또는 성능 모델링에 `Silicon Atlas`를 활용하실 경우 [CITATION.cff](CITATION.cff) 및 Zenodo DOI `10.5281/zenodo.25703539`를 인용해 주세요.
