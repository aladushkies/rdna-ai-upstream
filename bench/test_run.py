#!/usr/bin/env python3
"""Exercise the matrix workflow with synthetic subprocess output."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from . import run
except ImportError:
    import run


DIGEST = "a" * 64


class MatrixRunnerTests(unittest.TestCase):
    def test_request_throughput_keeps_requests_per_second(self):
        self.assertEqual(
            run.metric_values({"request_throughput": 2, "output_throughput": 512}),
            {"throughput": 2.0},
        )
        self.assertNotIn("throughput", run.metric_values({"output_throughput": 512}))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results = self.root / "results"
        self.model = self.root / "mock.gguf"
        self.model.touch()

    def invoke(self, cell, *args, repeats=1):
        matrix = self.root / "matrix.json"
        matrix.write_text(json.dumps({"defaults": {"repeats": repeats}, "cells": [cell]}))
        before = set(self.results.glob("*.jsonl"))
        command = ["run.py", "--matrix", str(matrix), "--results-dir", str(self.results), *args]
        with mock.patch.object(sys, "argv", command), mock.patch.object(run, "metadata", return_value={"gpu": "synthetic"}):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                status = run.main()
        path, = set(self.results.glob("*.jsonl")) - before
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return status, path, rows

    def test_vulkan_dry_run_lists_required_binary_and_execution_refuses_fallback(self):
        cell = {"engine": "llama.cpp", "backend": "vulkan", "model": "synthetic", "model_file": str(self.model)}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(run, "run_subprocess") as execution:
            status, _, rows = self.invoke(cell, "--dry-run")
            self.assertEqual(status, 0)
            self.assertEqual(rows[0]["status"], "dry-run")
            self.assertTrue(rows[0]["command"].startswith("$LLAMA_BENCH_VULKAN "))

            status, _, rows = self.invoke(cell)
            self.assertEqual(status, 1)
            self.assertIn("Set LLAMA_BENCH_VULKAN", rows[0]["error"])

            with mock.patch.dict(os.environ, {"LLAMA_BENCH_VULKAN": "llama-bench"}):
                status, _, rows = self.invoke(cell)
            self.assertEqual(status, 1)
            self.assertIn("different executable", rows[0]["error"])
            execution.assert_not_called()

    def test_vulkan_reads_both_native_llama_metrics_without_claiming_correctness(self):
        cell = {"engine": "llama.cpp", "backend": "vulkan", "model": "synthetic", "model_file": str(self.model)}
        stdout = json.dumps([
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 500.0},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 42.0},
        ], indent=2)
        with mock.patch.dict(os.environ, {"LLAMA_BENCH_VULKAN": "/stand/vulkan/llama-bench"}):
            with mock.patch.object(run, "probe", return_value="vulkan version"), mock.patch.object(
                run, "run_subprocess", return_value=(0, stdout, "", 0)
            ) as execution:
                status, _, rows = self.invoke(cell)
                execution.assert_called_once()
                self.assertEqual(execution.call_args.args[0][0], "/stand/vulkan/llama-bench")
                promotion_status, _, _ = self.invoke(cell, "--promote-baseline")

        self.assertEqual(status, 0)
        self.assertEqual(rows[0]["metrics"], {"pp_tok_s": 500.0, "tg_tok_s": 42.0})
        self.assertEqual(rows[1]["metrics_mean"], rows[0]["metrics"])
        self.assertEqual(rows[1]["stack"]["llama_cpp"], "vulkan version")
        self.assertEqual([row["correctness"]["status"] for row in rows], ["no-reference"] * 2)
        self.assertEqual(promotion_status, 2)

    def test_bad_metric_fails_aggregate_even_with_a_matching_reference_and_valid_repeat(self):
        cell = {"engine": "diffusers", "model": "synthetic", "quant": "fp16", "expected_sha256": DIGEST}
        valid = {"metrics": {"s_it": 0.3, "peak_vram_gb": 3.2}, "output_sha256": DIGEST}
        for bad_metrics in (None, float("nan"), float("inf"), 0, True):
            with self.subTest(bad_metrics=bad_metrics):
                metrics = {"s_it": 0.3}
                if bad_metrics is not None:
                    metrics["peak_vram_gb"] = bad_metrics
                bad = {"metrics": metrics, "output_sha256": DIGEST}
                outputs = [(0, json.dumps(payload), "", 0) for payload in (valid, bad)]
                with mock.patch.object(run, "run_subprocess", side_effect=outputs):
                    status, _, rows = self.invoke(cell, repeats=2)
                self.assertEqual(status, 1)
                self.assertEqual([row["status"] for row in rows], ["ok", "fail", "fail"])
                self.assertEqual(rows[0]["correctness"]["status"], "pass")
                self.assertEqual(rows[1]["metrics"], {"s_it": 0.3})
                self.assertIn("peak_vram_gb", rows[1]["error"])

    def test_vllm_reruns_cannot_reuse_previous_result_files_or_stdout(self):
        cell = {"engine": "vllm", "model": "synthetic", "expected_sha256": DIGEST}
        serving = {"request_throughput": 200, "mean_ttft_ms": 4, "mean_tpot_ms": 2, "output_sha256": DIGEST}
        artifacts = {"serve": serving, "latency": {"avg_latency": 0.5}}
        ports = (18001, 18002, 18003)
        client_ports = []

        def fake_benchmark(cmd, *_):
            step = cmd[2]
            flag = "--result-filename" if step == "serve" else "--output-json"
            if step == "serve":
                self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
                client_ports.append(int(cmd[cmd.index("--port") + 1]))
            if step in artifacts:
                Path(cmd[cmd.index(flag) + 1]).write_text(json.dumps(artifacts[step]))
            return 0, json.dumps(serving), "", 0

        with (
            mock.patch.object(run.subprocess, "Popen") as launch,
            mock.patch.object(run.urllib.request, "urlopen") as health,
            mock.patch.object(run, "loopback_port", side_effect=ports),
        ):
            launch.return_value.poll.return_value = None
            with mock.patch.object(run, "run_subprocess", side_effect=fake_benchmark):
                first_status, first_path, first_rows = self.invoke(cell)
                first_contents = first_path.read_bytes()
                del artifacts["latency"]
                second_status, second_path, second_rows = self.invoke(cell)
                del artifacts["serve"]
                third_status, third_path, third_rows = self.invoke(cell)

        self.assertEqual(client_ports, list(ports))
        for port, launched, contacted in zip(ports, launch.call_args_list, health.call_args_list, strict=True):
            command = launched.args[0]
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            self.assertEqual(command[command.index("--port") + 1], str(port))
            self.assertEqual(contacted.args[0], f"http://127.0.0.1:{port}/health")
        self.assertEqual((first_status, second_status, third_status), (0, 1, 1))
        self.assertEqual(first_rows[-1]["correctness"]["status"], "pass")
        self.assertEqual(first_rows[-1]["metrics_mean"], {"throughput": 200.0, "ttft": 4.0, "tpot": 2.0})
        self.assertEqual(first_path.read_bytes(), first_contents)
        self.assertIn("latency.json", second_rows[0]["error"])
        self.assertIn("serving.json", third_rows[0]["error"])
        self.assertEqual(third_rows[0]["metrics"], {})
        for path, expected_files in ((first_path, 2), (second_path, 1), (third_path, 0)):
            self.assertEqual(len(list((self.results / "logs" / path.stem).glob("*/*.json"))), expected_files)


if __name__ == "__main__":
    unittest.main(verbosity=2)
