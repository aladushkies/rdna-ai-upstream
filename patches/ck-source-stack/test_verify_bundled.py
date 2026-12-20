#!/usr/bin/env python3
"""Verify the CK patch stack against the bundled pinned PyTorch slice."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
PATCHES = HERE.parent
SPEC = importlib.util.spec_from_file_location("ck_verify", HERE / "verify.py")
verify_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_mod)

FIXTURES = {
    "CMakeLists.txt": PATCHES / "pytorch-first-line/pytorch-CMakeLists.txt",
    "aten/src/ATen/CMakeLists.txt": PATCHES / "pytorch-first-line/pytorch-ATen-CMakeLists.txt",
    "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp": PATCHES / "pytorch-compile-sdpa-rdna/pytorch-sdp_utils.cpp",
}


class BundledCkStackTests(unittest.TestCase):
    def make_source(self, root):
        for relative, fixture in FIXTURES.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixture, target)

    def test_bundled_main_slice_applies_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            scratch = root / "scratch"
            scratch.mkdir()
            self.make_source(source)
            result = verify_mod.verify(source, scratch, verify_mod.MAIN)
            self.assertEqual(result["status"], "SOURCE_SLICE_APPLY_VERIFIED")
            self.assertFalse(result["pytorch_built"])
            self.assertEqual(result["gpu_runs"], 0)

    def test_tampered_slice_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            scratch = root / "scratch"
            scratch.mkdir()
            self.make_source(source)
            target = source / "CMakeLists.txt"
            target.write_bytes(target.read_bytes() + b"\n# tamper\n")
            with self.assertRaisesRegex(ValueError, "differs from upstream"):
                verify_mod.verify(source, scratch, verify_mod.MAIN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
