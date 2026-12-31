#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Automated CPU-only verification test suite for Silicon Atlas (JOSS review suite)."""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_dataset_bundle import STRIP_KEYS, build_summary_row, package_bundle, sanitize  # noqa: E402


class TestSiliconAtlasCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = REPO_ROOT / "data"
        cls.csv_path = cls.data_dir / "silicon_atlas_40gpu_summary.csv"
        cls.json_path = cls.data_dir / "silicon_atlas_40gpu_clean.json"
        cls.jsonl_path = cls.data_dir / "silicon_atlas_40gpu.jsonl"

        with cls.csv_path.open(encoding="utf-8", newline="") as f:
            cls.csv_rows = list(csv.DictReader(f))
        cls.clean_db = json.loads(cls.json_path.read_text(encoding="utf-8"))
        cls.jsonl_rows = [
            json.loads(line) for line in cls.jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    def test_corpus_cardinality_and_segments(self) -> None:
        self.assertEqual(len(self.csv_rows), 40)
        self.assertEqual(len(self.jsonl_rows), 40)
        self.assertEqual(self.clean_db["count"], 40)
        self.assertEqual(len(self.clean_db["gpus"]), 40)

        archs = {r["sm_arch"] for r in self.csv_rows}
        self.assertEqual(len(archs), 9, f"Expected 9 SM architectures, got {sorted(archs)}")

        dies = {r["die"] for r in self.csv_rows}
        self.assertEqual(len(dies), 18, f"Expected 18 silicon dies, got {sorted(dies)}")

        seg_counts = {}
        for r in self.csv_rows:
            seg_counts[r["segment"]] = seg_counts.get(r["segment"], 0) + 1
        self.assertEqual(seg_counts, {"DC": 12, "WS": 9, "Consumer": 19})

    def test_zero_rental_metadata_leaks(self) -> None:
        raw_text = self.json_path.read_text(encoding="utf-8")
        for key in STRIP_KEYS:
            self.assertNotIn(f'"{key}"', raw_text, f"Unsanitized metadata key leaked: {key}")

    def test_sm120a_consumer_mxfp8_unthrottled_invariant(self) -> None:
        sm120_consumer = [
            r for r in self.csv_rows if r["sm_arch"] == "sm_120a" and r["segment"] == "Consumer"
        ]
        self.assertEqual(len(sm120_consumer), 6)
        for r in sm120_consumer:
            fp8_fsc = float(r["fp8_accf32_f_sm_c"])
            mxfp8_fsc = float(r["mxfp8_accf32_f_sm_c"])
            fp8_tf = float(r["fp8_accf32_tflops"])
            mxfp8_tf = float(r["mxfp8_accf32_tflops"])
            self.assertAlmostEqual(fp8_fsc, 1023.0, delta=3.0)
            self.assertAlmostEqual(mxfp8_fsc, 2045.0, delta=3.0)
            ratio = mxfp8_tf / fp8_tf
            self.assertGreaterEqual(ratio, 1.95, f"{r['gpu_name']} MXFP8/FP8 ratio {ratio:.3f} < 1.95")
            self.assertLessEqual(ratio, 2.02, f"{r['gpu_name']} MXFP8/FP8 ratio {ratio:.3f} > 2.02")

        sm120_ws = [r for r in self.csv_rows if r["sm_arch"] == "sm_120a" and r["segment"] == "WS"]
        self.assertEqual(len(sm120_ws), 4)
        for r in sm120_ws:
            self.assertAlmostEqual(float(r["fp8_accf32_f_sm_c"]), 2045.0, delta=4.0)
            self.assertAlmostEqual(float(r["mxfp8_accf32_f_sm_c"]), 2045.0, delta=4.0)

    def test_mufu_ex2_invariance_and_b300_doubling(self) -> None:
        b300_rows = [r for r in self.csv_rows if r["sm_arch"] == "sm_103a"]
        other_rows = [r for r in self.csv_rows if r["sm_arch"] != "sm_103a"]
        self.assertEqual(len(b300_rows), 1)
        self.assertEqual(len(other_rows), 39)
        self.assertAlmostEqual(float(b300_rows[0]["mufu_ex2_ops_per_cyc_sm"]), 31.92, delta=0.05)
        for r in other_rows:
            v = float(r["mufu_ex2_ops_per_cyc_sm"])
            self.assertGreaterEqual(v, 15.60, f"{r['gpu_name']} MUFU.EX2={v}")
            self.assertLessEqual(v, 16.05, f"{r['gpu_name']} MUFU.EX2={v}")

    def test_memory_and_tma_extremes(self) -> None:
        by_name = {r["gpu_name"]: r for r in self.csv_rows}
        self.assertAlmostEqual(float(by_name["NVIDIA RTX PRO 6000 Blackwell Server Edition"]["peak_l2_gbs"]), 39819.3, delta=1.0)
        self.assertAlmostEqual(float(by_name["NVIDIA RTX 6000 Ada Generation"]["dram_cold_ns"]), 192.0, delta=0.5)
        for name in ("NVIDIA B200", "NVIDIA B300 SXM6 AC"):
            store = float(by_name[name]["tma_store_gbs"])
            red = float(by_name[name]["tma_reduce_gbs"])
            self.assertGreaterEqual(red / store, 0.96)

    def test_sanitizer_and_roundtrip_packaging(self) -> None:
        sample = {
            "name": "Test GPU",
            "vast_meta": {"secret": 1},
            "host_id": 12345,
            "nested": [{"machine_id": 99, "keep": "ok"}],
        }
        cleaned = sanitize(sample)
        self.assertNotIn("vast_meta", cleaned)
        self.assertNotIn("host_id", cleaned)
        self.assertEqual(cleaned["nested"], [{"keep": "ok"}])

        with tempfile.TemporaryDirectory() as tmp:
            stats = package_bundle(self.json_path, pathlib.Path(tmp))
            self.assertEqual(stats["gpus"], 40)
            with (pathlib.Path(tmp) / "silicon_atlas_40gpu_summary.csv").open(encoding="utf-8") as f:
                re_csv = list(csv.DictReader(f))
            self.assertEqual(len(re_csv), 40)
            self.assertEqual(re_csv[0]["gpu_name"], self.csv_rows[0]["gpu_name"])

    def test_cuda_probe_sources_present(self) -> None:
        src_dir = REPO_ROOT / "src"
        for cu in ("multi_arch_atlas.cu", "b200_atlas.cu", "b200_atlas_p2.cu", "b200_atlas_p3.cu"):
            p = src_dir / cu
            self.assertTrue(p.exists() and p.stat().st_size > 5000, f"Missing CUDA source: {cu}")


if __name__ == "__main__":
    unittest.main()
