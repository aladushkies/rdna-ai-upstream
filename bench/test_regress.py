#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

try:
    from regress import compare_files
except ModuleNotFoundError:
    from bench.regress import compare_files


def row(metric=100, gpu="RX 9070 XT", correctness="pass"):
    return {
        "cell": {"engine": "vllm", "backend": "rocm", "model": "m",
                 "quant": "fp16", "ctx": 2048, "batch": 1},
        "stack": {"gpu": gpu, "rocm": "10.2.0", "driver": "d",
                  "torch": "2.16.0+rocm10.2", "vllm": "0.34.0",
                  "llama_cpp": None, "python": "3.12.3"},
        "status": "ok",
        "correctness": {"status": correctness},
        "metrics_mean": {"throughput": metric},
    }


class RegressTests(unittest.TestCase):
    def write(self, root, name, rows):
        path = root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_same_stack_no_regression(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertFalse(compare_files(
                self.write(root, "current.jsonl", [row(99)]),
                self.write(root, "baseline.jsonl", [row(100)]), root))

    def test_missing_metric_and_different_gpu_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = row(100, gpu="RX 7800 XT")
            current["metrics_mean"] = {}
            self.assertTrue(compare_files(
                self.write(root, "current.jsonl", [current]),
                self.write(root, "baseline.jsonl", [row(100)]), root))

    def test_no_reference_is_not_baseline_eligible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(compare_files(
                self.write(root, "current.jsonl", [row(100, correctness="no-reference")]),
                self.write(root, "baseline.jsonl", [row(100)]), root))

    def test_unknown_only_metrics_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = row(100); current["metrics_mean"] = {"mystery": 1}
            baseline = row(100); baseline["metrics_mean"] = {"mystery": 1}
            self.assertTrue(compare_files(
                self.write(root, "current.jsonl", [current]),
                self.write(root, "baseline.jsonl", [baseline]), root))

    def test_duplicate_aggregates_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(compare_files(
                self.write(root, "current.jsonl", [row(100), row(101)]),
                self.write(root, "baseline.jsonl", [row(100)]), root))
            self.assertTrue(compare_files(
                self.write(root, "current2.jsonl", [row(100)]),
                self.write(root, "baseline2.jsonl", [row(100), row(99)]), root))

    def test_invalid_jsonl_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = root / "current.jsonl"
            current.write_text("{broken\n")
            self.assertTrue(compare_files(
                current, self.write(root, "baseline.jsonl", [row(100)]), root))


if __name__ == "__main__":
    unittest.main(verbosity=2)
