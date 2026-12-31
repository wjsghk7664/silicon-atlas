#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Package and sanitize 40-GPU NVIDIA Silicon Microarchitecture Atlas bundles."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import shutil
from typing import Any, Dict, List

STRIP_KEYS = {
    "vast_meta",
    "cost_est_usd",
    "instance_id",
    "offer_id",
    "machine_id",
    "host_id",
    "dph_total",
    "est_cost_usd",
}


def sanitize(obj: Any) -> Any:
    """Recursively strip host/rental metadata keys from raw probe JSON."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items() if k not in STRIP_KEYS}
    if isinstance(obj, list):
        return [sanitize(x) for x in obj]
    return obj


def build_summary_row(idx: int, cg: Dict[str, Any]) -> Dict[str, Any]:
    tc = cg.get("tc_full") or {}

    def pick_tc(*keys: str):
        for k in keys:
            if k in tc and isinstance(tc[k], dict):
                return tc[k].get("tflops"), tc[k].get("f_sm_c")
        return None, None

    fp16_f16_tf, _ = pick_tc("FP16_accF16_m16n8k16", "FP16_accF16_m16n8k8", "FP16_accF16_m8n8k4", "WGMMA_FP16_accF16_SS")
    fp16_f32_tf, _ = pick_tc("FP16_accF32_m16n8k16", "FP16_accF32_m16n8k8", "FP16_accF32_m8n8k4", "WGMMA_FP16_accF32_RS", "FP16_accF32", "FP16_2CTA_N256")
    fp8_f32_tf, fp8_f32_fsc = pick_tc("FP8_E4M3_accF32_m16n8k32", "WGMMA_FP8_accF32_SS", "FP8_accF32", "FP8_2CTA_N256")
    mxfp8_tf, mxfp8_fsc = pick_tc("MXFP8_blk32_UE8M0_m16n8k32", "MXFP8", "MXFP8_K32_2CTA")
    nvfp4_tf, nvfp4_fsc = pick_tc("NVFP4_blk16_UE4M3_m16n8k64", "NVFP4", "NVFP4_ULTRA_K96_2CTA")
    mxfp4_tf, _ = pick_tc("MXFP4_blk32_UE8M0_m16n8k64", "MXFP4", "MXFP4_ULTRA_K96_2CTA")
    int8_tf, _ = pick_tc("INT8_m16n8k32", "INT8_m8n8k16")
    int4_tf, _ = pick_tc("INT4_m16n8k64", "INT4_m8n8k32")

    return {
        "rank_id": idx,
        "gpu_name": cg["name"],
        "sm_arch": cg["sm_arch"],
        "die": cg["die"],
        "segment": cg["segment"],
        "sm_count": cg["sm_count"],
        "vram_gb": cg["vram_gb"],
        "l2_mib": cg["l2_mib"],
        "smem_optin_kib": cg["smem_optin_kib"],
        "tdp_w": cg["tdp_w"],
        "boost_ghz": cg["boost_ghz"],
        "peak_l2_gbs": cg["peak_l2_gbs"],
        "dram_read_gbs": cg["dram_read_gbs"],
        "dram_copy_gbs": cg["dram_copy_gbs"],
        "l2_hit_ns": cg["dram_cg_ns"],
        "dram_cold_ns": cg["dram_ca_ns"],
        "mufu_ex2_ops_per_cyc_sm": cg["mufu_ex2"],
        "mufu_rcp_ops_per_cyc_sm": cg["mufu_rcp"],
        "fp64_ops_per_cyc_sm": cg["fp64"],
        "atomic_pop_cyc": cg["atomic_cyc"],
        "fp16_accf16_tflops": fp16_f16_tf,
        "fp16_accf32_tflops": fp16_f32_tf,
        "fp8_accf32_tflops": fp8_f32_tf,
        "mxfp8_accf32_tflops": mxfp8_tf,
        "nvfp4_tflops": nvfp4_tf,
        "mxfp4_tflops": mxfp4_tf,
        "int8_tops": int8_tf,
        "int4_tops": int4_tf,
        "fp8_accf32_f_sm_c": fp8_f32_fsc,
        "mxfp8_accf32_f_sm_c": mxfp8_fsc,
        "nvfp4_f_sm_c": nvfp4_fsc,
        "tma_store_gbs": cg.get("tma_store_gbs"),
        "tma_reduce_gbs": cg.get("tma_reduce_gbs"),
        "tensormap_replace_cyc": cg.get("tensormap_replace_cyc"),
    }


def package_bundle(db_json: pathlib.Path, out_dir: pathlib.Path, raw_dir: pathlib.Path | None = None) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    db = json.loads(db_json.read_text(encoding="utf-8"))
    clean_gpus: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    raw_count = 0

    for idx, g in enumerate(db["gpus"], start=1):
        cg = sanitize(g)
        clean_gpus.append(cg)
        summary_rows.append(build_summary_row(idx, cg))

        if raw_dir is not None:
            raw_out = out_dir / "raw_sanitized"
            raw_out.mkdir(parents=True, exist_ok=True)
            fnames = (
                ("b200_atlas_raw.json", "b200_atlas_p2_raw.json", "b200_atlas_p3_raw.json")
                if cg.get("file") == "b200_atlas_raw.json+p2+p3"
                else (cg.get("file", ""),)
            )
            for fname in fnames:
                if not fname:
                    continue
                src = raw_dir / fname
                if src.exists():
                    raw = sanitize(json.loads(src.read_text(encoding="utf-8")))
                    (raw_out / fname).write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
                    raw_count += 1

    clean_db = {
        "dataset_name": "NVIDIA GPU Silicon Microarchitecture Atlas (40 GPUs, sm_70 to sm_120a)",
        "version": "1.0.0",
        "date_collected": "2026-12",
        "author": "Yooho Song (Independent Systems Researcher, Seoul, South Korea)",
        "license": {"data": "CC-BY-4.0", "code": "MIT"},
        "count": len(clean_gpus),
        "gpus": clean_gpus,
    }
    (out_dir / "silicon_atlas_40gpu_clean.json").write_text(
        json.dumps(clean_db, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "silicon_atlas_40gpu.jsonl").open("w", encoding="utf-8") as f:
        for row in summary_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "silicon_atlas_40gpu_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    return {"gpus": len(clean_gpus), "raw_files": raw_count}


def main() -> None:
    p = argparse.ArgumentParser(description="Package sanitized 40-GPU Silicon Atlas outputs.")
    p.add_argument("--db-json", type=pathlib.Path, default=pathlib.Path("data/silicon_atlas_40gpu_clean.json"))
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data"))
    p.add_argument("--raw-dir", type=pathlib.Path, default=None)
    args = p.parse_args()
    stats = package_bundle(args.db_json, args.out_dir, args.raw_dir)
    print(f"Packaged {stats['gpus']} GPUs ({stats['raw_files']} raw files) -> {args.out_dir}")


if __name__ == "__main__":
    main()
