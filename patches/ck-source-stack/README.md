# CK SDPA baseline and candidate from one source revision

All three existing patches apply together to PyTorch main
`ebe6272a1b947b14158b75c6ad662c3be82813fd` and to
`3136e671b6655d0fc6b0ac390914ce030fdb473c`, the source revision declared
by the inspected Linux CPython 3.12 stock PyTorch 2.16 ROCm 10.2 and CUDA
13.2 wheels. This was checked on the actual three files fetched at each
commit. Earlier per-patch tests used CMake
fixtures from `859bf365afe2fe610a43baa39b41098fe7478d26` and the C++ fixture
from `ebe6272a1b947b14158b75c6ad662c3be82813fd`. The two validation routes
exercise different things: CK decision logic and applicability as a stack.

```bash
python3 -B patches/ck-source-stack/verify.py \
  --source /abs/pytorch-exact-checkout-or-source-slice --scratch /abs/scratch
# To verify the stock wheel's source tree, add:
# --source-sha 3136e671b6655d0fc6b0ac390914ce030fdb473c
```

The verifier checks upstream file digests, reapplies the ordered stack to a
temporary copy, and records the patch and candidate file digests. It needs
Git and the three files at their original paths. No full checkout, network,
CMake, PyTorch installation or GPU is required for this preflight. It makes
no changes to the supplied source tree.

## Later build and test matrix

Pick one verified source revision and prepare two clean PyTorch source
trees at that same SHA. Use the existing stock wheel separately for a
baseline smoke or HIP/CUDA comparison. For candidate attribution, build
both source trees with matching settings.
Keep the SDK, compiler, Python, dependencies, container, ROCm targets and
all CMake options equal. Use both target architectures for the comparison,
`PYTORCH_ROCM_ARCH='gfx1101;gfx1201'`. Apply the patches in this order to
the candidate tree and save its diff and verifier report alongside the
resulting wheel hashes:

1. `pytorch-first-line/pytorch-ck-sdpa-gfx12-default.patch`
2. `pytorch-compile-sdpa-rdna/pytorch-ck-sdpa-gfx11-default.patch`
3. `pytorch-compile-sdpa-rdna/pytorch-sdp-utils-ck-sanity.patch`

Run a clean install in separate baseline/candidate environments. On both
`gfx1101` and `gfx1201`, test actual SDPA AUTO, forced MATH, forced FLASH
and forced EFFICIENT with fixed inputs and dropout disabled. Capture
forward/backward, numerical errors, trace or runtime logs for the
actual GPU kernel, and end-to-end availability. Run the default AOTriton
and the explicit CK preference in fresh processes. If CK is deliberately
absent, check a clean fallback/unavailable outcome. The CK candidate is
separate from any repair for missing AOTriton images. Only after numerical
and kernel checks compare build time, wheel size and runtime measurements.

The original patch descriptions cite a nightly ROCm failure. The exact
source checks here establish CMake defaults and patch applicability. They
leave the cause of the nightly failure and its relevance to the stock
release unresolved.
