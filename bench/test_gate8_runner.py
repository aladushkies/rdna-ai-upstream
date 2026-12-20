#!/usr/bin/env python3
"""Offline regression tests for the qualification runner and probe evidence."""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "gate8-runner-draft1.py"
SPEC = importlib.util.spec_from_file_location("gate8_runner", RUNNER)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
GPU = {"torch": "test-fixture", "hip": "test-fixture", "gpu": "test-fixture",
       "capability": [12, 0], "cuda_available": True}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixture_rows(name):
    for case in runpy.run_path(str(HERE / f"{name}.py"))["cells"]():
        row = dict(case, ok=True, output_device="cuda:0")
        if name == "op-dtype-matrix-draft2":
            row.update(cpu_fallback=False, output_dtype="torch.float32", ms_per_call=1.0,
                       output_devices=["cuda:0"], reference_device="cpu",
                       max_abs_diff_vs_cpu_reference=0.0)
        elif name == "sdpa-probe-draft2":
            row.update(ms_per_call=1.0, max_abs_diff_vs_fp32_math=0.0)
        else:
            row.update(eager_ms_per_call=2.0, compiled_ms_per_call=1.0, compile_first_call_s=1.0,
                       speedup_vs_eager=2.0, max_abs_diff_vs_eager=0.0, graph_break_count=0,
                       graph_count=1, eager_output_device="cuda:0")
            if case["dynamic"]:
                row.update(dynamic_second_shape_ok=True, dynamic_second_shape_device="cuda:0",
                           dynamic_second_call_s=0.1, dynamic_second_max_abs_diff_vs_eager=0.0,
                           dynamic_second_eager_device="cuda:0")
        yield row


class QualificationRunnerTests(unittest.TestCase):
    def test_dry_runs_are_isolated_and_index_each_planned_case(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            first = subprocess.run([sys.executable, str(RUNNER), "--dry-run", "--results-dir", str(root)],
                                   cwd=root, capture_output=True, text=True, check=True)
            first_dir = next(root.iterdir())
            snapshot = {p.relative_to(first_dir): p.read_bytes() for p in first_dir.rglob("*") if p.is_file()}
            # Run a second plan in the same results root and verify the first remains byte-for-byte intact.
            args = [str(RUNNER), "--dry-run", "--results-dir", str(root)]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(len(list(root.iterdir())), 2)
            self.assertEqual(snapshot, {p: (first_dir / p).read_bytes() for p in snapshot})
            summary = json.loads(snapshot[Path("summary.json")])
            self.assertEqual(summary["qualification_status"], "dry-run", first.stdout)
            self.assertEqual([summary["gates"][str(n)]["cells_total"] for n in range(1, 5)],
                             [1, 64, 176, 32])
            self.assertEqual([summary["gates"][str(n)]["status"] for n in range(5, 8)], ["not-run"] * 3)
            cases = load_jsonl(first_dir / summary["case_index"]["jsonl"])
            self.assertEqual(len(cases), 273)
            self.assertEqual(len({case["case_id"] for case in cases}), len(cases))
            for case in cases:
                self.assertEqual(case["run_id"], summary["run_id"])
                self.assertEqual(case["status"], "planned")
                gate = summary["gates"][str(case["gate"])]
                row = load_jsonl(first_dir / case["source_jsonl"])[case["line"] - 1]
                self.assertEqual(case["parameters"], {k: row[k] for k in case["parameters"]})
                self.assertEqual(case["probe_sha256"], hashlib.sha256((HERE / gate["probe"]).read_bytes()).hexdigest())

    def run_stand_fixture(self, directory, modify=None, smoke=None):
        called = []

        def run_fixture(cmd, log, timeout):
            log.write_text("Synthetic evidence only\n")
            if cmd[1] == "-c":
                called.append("smoke")
                row = dict(GPU, kind="gate1-install-smoke", mode="cuda", output_device="cuda:0",
                           architecture="gfx1201", output=[[4.0, 8.0]], ok=True)
                row.update(smoke or {})
                return 0, json.dumps(row), 0.0

            name = Path(cmd[1]).stem
            called.append(name)
            rows = list(fixture_rows(name))
            if modify:
                modify(name, rows)
            path = Path(cmd[cmd.index("--out") + 1])
            with path.open("w") as sink:
                print(json.dumps({"meta": dict(GPU, kind=name)}), file=sink)
                for row in rows:
                    print(row if isinstance(row, str) else json.dumps(row), file=sink)
            return 0, "", 0.0

        args = [str(RUNNER), "--device", "cuda", "--results-dir", str(directory)]
        with (patch.object(sys, "argv", args), patch.object(runner, "run_step", side_effect=run_fixture),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(runner.main(), 1)
        out = next(Path(directory).iterdir())
        return json.loads((out / "summary.json").read_text()), load_jsonl(out / "case-evidence.jsonl"), called

    def test_complete_probe_fixtures_still_require_qualification_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, cases, called = self.run_stand_fixture(directory)
        self.assertEqual(summary["qualification_status"], "incomplete")
        self.assertEqual([summary["gates"][str(n)]["status"] for n in range(1, 5)], ["ok"] * 4)
        self.assertEqual(len(called), 4)
        self.assertTrue(all(case["status"] == "ok" for case in cases))

    def test_failed_smoke_blocks_cuda_probes(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, cases, called = self.run_stand_fixture(directory, smoke={"hip": None})
        self.assertEqual(called, ["smoke"])
        self.assertEqual(summary["qualification_status"], "red")
        self.assertEqual(summary["gates"]["1"]["status"], "red")
        self.assertEqual([summary["gates"][str(n)]["status"] for n in range(2, 5)], ["not-run"] * 3)
        self.assertEqual(sum(case["status"] == "not-run" for case in cases), 272)

    def test_bad_evidence_cannot_be_masked_by_successful_cases(self):
        def damage(name, rows):
            if name == "op-dtype-matrix-draft2":
                del rows[0]
                rows.append(dict(rows[0]))
                rows.append("{broken")
                rows[1]["output_devices"].append("cpu")
            elif name == "sdpa-probe-draft2":
                for row in rows:
                    if row["backend"] != "math":
                        row.update(ok=False, error="fixture: unavailable")
                rows[2]["max_abs_diff_vs_fp32_math"] = float("nan")
            else:
                rows[0].update(compiled_ms_per_call=3.0, speedup_vs_eager=2 / 3)
                rows[-1]["dynamic_second_shape_device"] = "cpu"

        with tempfile.TemporaryDirectory() as directory:
            summary, cases, _ = self.run_stand_fixture(directory, modify=damage)
        self.assertEqual(summary["qualification_status"], "red")
        self.assertEqual([summary["gates"][str(n)]["status"] for n in range(2, 5)], ["red"] * 3)
        issues = "\n".join(summary["gates"]["2"]["issues"])
        self.assertIn("duplicate case", issues)
        self.assertIn("expected cases", issues)
        self.assertIn("Expecting property name", issues)
        issues = "\n".join(summary["gates"]["3"]["issues"])
        self.assertIn("non-finite JSON value", issues)
        self.assertIn("no successful forced flash", issues)
        reasons = {case["reason"] for case in cases}
        self.assertIn("an op output is missing device evidence or on a different device", reasons)
        self.assertIn("compiled execution was slower than eager", reasons)
        self.assertIn("second dynamic shape has no successful result on the requested device", reasons)

    def test_timeout_preserves_process_output(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "timeout.log"
            cmd = [sys.executable, "-u", "-c", "import time; print('started'); time.sleep(10)"]
            code, out, _ = runner.run_step(cmd, log, 1)
            self.assertEqual(code, 124)
            self.assertEqual(out, "started\n")
            self.assertIn("TIMEOUT after 1s", log.read_text())


class ProbeEvidenceTests(unittest.TestCase):
    def test_sdpa_forces_cpu_math_reference_and_rejects_nonfinite_output(self):
        probe = runpy.run_path(str(HERE / "sdpa-probe-draft2.py"))
        cell = next(cell for cell in probe["cells"]() if cell["backend"] == "flash")
        torch = MagicMock()
        torch.isfinite.return_value.all.return_value.item.return_value = True
        ref, out = MagicMock(), MagicMock()
        checked = out.cpu.return_value.float.return_value
        checked.__sub__.return_value.abs.return_value.max.return_value = float("nan")
        backends = []

        @contextlib.contextmanager
        def backend_context(_torch, backend):
            backends.append(backend)
            yield

        functionals = MagicMock()
        functionals.scaled_dot_product_attention.side_effect = [ref, out, out]
        run_cell = probe["run_cell"]
        with patch.dict(run_cell.__globals__, backend_context=backend_context):
            result = run_cell(torch, functionals, cell, "cpu", 1)
        self.assertEqual(backends, ["math", "flash"])
        self.assertFalse(result["ok"])
        self.assertIn("non-finite", result["error"])
        self.assertNotIn("max_abs_diff_vs_fp32_math", result)

    def test_op_probe_records_fallback_in_a_tuple_index_tensor(self):
        probe = runpy.run_path(str(HERE / "op-dtype-matrix-draft2.py"))
        tensors = [MagicMock(), MagicMock()]
        for tensor, device in zip(tensors, ("cuda:0", "cpu")):
            tensor.device.type = device.split(":")[0]
            tensor.device.__str__.return_value = device
            tensor.is_floating_point.return_value = False
            tensor.is_complex.return_value = False
        run_cell = probe["run_cell"]
        with patch.dict(run_cell.__globals__, build=lambda *_: lambda: tuple(tensors)):
            result = run_cell(MagicMock(), MagicMock(), {"op": "topk", "dtype": "fp32"}, "cuda", 1)
        self.assertTrue(result["ok"])
        self.assertTrue(result["cpu_fallback"])
        self.assertEqual(result["output_devices"], ["cuda:0", "cpu"])

    def test_compile_probe_rejects_nonfinite_difference(self):
        probe = runpy.run_path(str(HERE / "compile-probe-draft1.py"))
        ref, out = MagicMock(), MagicMock()
        ref.shape = out.shape = (2, 2)
        checked = out.cpu.return_value.float.return_value
        checked.__sub__.return_value.abs.return_value.max.return_value = float("inf")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            probe["max_difference"](out, ref)

    def test_compile_patterns_reuse_the_same_callable_at_both_lengths(self):
        class ShapeTensor:
            def __init__(self, *shape):
                self.shape = shape

            def to(self, *_):
                return self

            def transpose(self, dim1, dim2):
                shape = list(self.shape)
                shape[dim1], shape[dim2] = shape[dim2], shape[dim1]
                return ShapeTensor(*shape)

            def reshape(self, *shape):
                if shape[-1] == -1:
                    shape = (*shape[:-1], math.prod(self.shape) // math.prod(shape[:-1]))
                if math.prod(self.shape) != math.prod(shape):
                    raise ValueError(f"cannot reshape {self.shape} to {shape}")
                return ShapeTensor(*shape)

            def __matmul__(self, other):
                if self.shape[-1] != other.shape[0]:
                    raise ValueError(f"incompatible matmul: {self.shape}, {other.shape}")
                return ShapeTensor(*self.shape[:-1], other.shape[-1])

        probe = runpy.run_path(str(HERE / "compile-probe-draft1.py"))
        torch = MagicMock()
        torch.randn.side_effect = lambda *shape, generator: ShapeTensor(*shape)
        functionals = MagicMock()
        functionals.silu.side_effect = lambda x: x
        functionals.scaled_dot_product_attention.side_effect = lambda q, *_args, **_kwargs: q
        for pattern, batch in (("mlp", 8), ("attention", 2)):
            with self.subTest(pattern=pattern):
                fn, first_inputs = probe["build"](torch, functionals, pattern, torch.bfloat16, "cpu", seq=512)
                _, second_inputs = probe["build"](torch, functionals, pattern, torch.bfloat16, "cpu", seq=256)
                self.assertEqual(fn(*first_inputs).shape, (batch, 512, 1024))
                self.assertEqual(fn(*second_inputs).shape, (batch, 256, 1024))


if __name__ == "__main__":
    unittest.main()


class TolerancePolicyTests(unittest.TestCase):
    def test_absurd_differences_are_not_ok(self):
        cases = [
            (2, {"dtype": "fp32"}, {"ok": True, "cpu_fallback": False,
             "output_device": "cuda:0", "output_dtype": "torch.float32",
             "output_devices": ["cuda:0"], "ms_per_call": 1.0,
             "max_abs_diff_vs_cpu_reference": 1e30}),
            (3, {"dtype": "bf16"}, {"ok": True, "output_device": "cuda:0",
             "ms_per_call": 1.0, "max_abs_diff_vs_fp32_math": 1e30}),
            (4, {"dtype": "bf16", "dynamic": False}, {"ok": True,
             "output_device": "cuda:0", "eager_output_device": "cuda:0",
             "eager_ms_per_call": 2.0, "compiled_ms_per_call": 1.0,
             "compile_first_call_s": 1.0, "speedup_vs_eager": 2.0,
             "max_abs_diff_vs_eager": 1e30, "graph_count": 1,
             "graph_break_count": 0}),
        ]
        for gate, case, row in cases:
            with self.subTest(gate=gate):
                status, reason = runner.assess_cell(gate, case, row, "cuda")
                self.assertEqual(status, "red")
                self.assertIn("exceeds", reason)

    def test_gate2_without_reference_is_review_not_ok(self):
        status, reason = runner.assess_cell(
            2, {"dtype": "fp32"},
            {"ok": True, "cpu_fallback": False, "output_device": "cuda:0",
             "output_dtype": "torch.float32", "output_devices": ["cuda:0"],
             "ms_per_call": 1.0},
            "cuda",
        )
        self.assertEqual(status, "review")
        self.assertIn("without CPU numerical reference", reason)
