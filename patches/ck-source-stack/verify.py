#!/usr/bin/env python3
"""Verify the three CK/SDPA candidates against one actual PyTorch source pin."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

MAIN = "ebe6272a1b947b14158b75c6ad662c3be82813fd"
STOCK = "3136e671b6655d0fc6b0ac390914ce030fdb473c"
PATCH_ROOT = Path(__file__).resolve().parents[1]
PATCHES = (
    "pytorch-first-line/pytorch-ck-sdpa-gfx12-default.patch",
    "pytorch-compile-sdpa-rdna/pytorch-ck-sdpa-gfx11-default.patch",
    "pytorch-compile-sdpa-rdna/pytorch-sdp-utils-ck-sanity.patch",
)
MAIN_FILES = {
    # SHA-256 of exact upstream bytes, then SHA-256 after applying all three patches.
    "CMakeLists.txt": (
        "4839f1baf6cf9842466a1ea9f1f4c88701bf4f03946051ec3052e8ab195beb4e",
        "927f7bce109553b25f705cda07da4b77b7072ceb2a5b210b03ba4eef5f378fd8",
    ),
    "aten/src/ATen/CMakeLists.txt": (
        "0ffc458d390f67f99a7df5cc8aaec315f2a7ccf1c9dc73daaa36c78bf682b1cb",
        "7d5b2e5c016284db6e759da18a070af53b2c7e591af9f0f918b5e8da980521ea",
    ),
    "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp": (
        "4334250ea6ab2c9d0fef4e5b87e039fb330b4b689eeeb77364ceb9a924fa8242",
        "ab6650e0f4fdbf4bd943831d9b716d0d4480e7512bc82d2dd7ab053b97787c10",
    ),
}
STOCK_FILES = {
    "CMakeLists.txt": (
        "e6593295501ce90c908673e552ea199077bf1bf9b806d5b6124326b5571844e0",
        "eab6c613b1d16951f9d42f7328102629eac744444fa8cb6cb0c3f166eacad670",
    ),
    "aten/src/ATen/CMakeLists.txt": (
        "2aba6e258fbf1d18c338fbe3faff63568a4920b9eb65cef17f1ccc7a4c794c73",
        "2424a4236a3f2301111b3b2e21e8cc25d4176b64689e115a3d48c8c0709135c5",
    ),
    "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp": (
        "29b63917c3c5d9c15113af84782e1dc15a5303679602077700c920c752486df8",
        "64c78ed963cf4db1d66eb7c83dfd1e1f204557770edb423fe5c65d2782d3dc97",
    ),
}
BASES = {MAIN: MAIN_FILES, STOCK: STOCK_FILES}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(source, scratch, source_sha):
    files = BASES[source_sha]
    # Work in an isolated git work tree so apply cannot affect the supplied source.
    with tempfile.TemporaryDirectory(prefix="ck-source-stack-", dir=scratch) as temporary:
        root = Path(temporary)
        subprocess.run(["git", "init", "--quiet", str(root)], check=True)
        for name, (baseline, _) in files.items():
            raw = (source / name).read_bytes()
            if digest(raw) != baseline:
                raise ValueError(f"{name} differs from upstream {source_sha}")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)

        patch_records = []
        for relative in PATCHES:
            patch = PATCH_ROOT / relative
            raw = patch.read_bytes()
            for flags in (["--check"], []):
                subprocess.run(
                    ["git", "-C", str(root), "apply", *flags, "-"],
                    input=raw,
                    check=True,
                )
            patch_records.append({"path": relative, "sha256": digest(raw)})

        changed = {
            file.relative_to(root).as_posix()
            for file in root.rglob("*")
            if file.is_file() and ".git" not in file.relative_to(root).parts
        }
        if changed != files.keys():
            raise ValueError("the patch stack changed the expected file inventory")
        for name, (_, candidate) in files.items():
            if digest((root / name).read_bytes()) != candidate:
                raise ValueError(f"{name} differs from the verified patch output")

    return {
        "status": "SOURCE_SLICE_APPLY_VERIFIED",
        "pytorch_source_sha": source_sha,
        "patches": patch_records,
        "files": {
            name: {"baseline_sha256": baseline, "candidate_sha256": candidate}
            for name, (baseline, candidate) in files.items()
        },
        "pytorch_built": False,
        "gpu_runs": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--source-sha", choices=BASES, default=MAIN)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.source, args.scratch, args.source_sha), indent=2))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"source stack blocked: {error}\n")


if __name__ == "__main__":
    main()
