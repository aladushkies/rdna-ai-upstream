**APPROVED WITH NOTES** for this local defensive guard patch. Neither of Qwen's CRITICAL findings is a real control-flow defect. All five guards block their intended Triton paths on ROCm. One pre-existing backend-selection edge case bypasses the dispatcher guard and needs a follow-up before integration.

I read all four requested files in full and inspected a clean local vLLM checkout at the exact stated revision, 6ddf09533610343abc106d27cc8370e9705d6737. References to vllm/ files below use that unpatched revision; hip-guards.patch references identify the additions under review.

**Independent checks of both CRITICAL claims**

1. Dispatcher fallthrough (qwen-draft.md:11): incorrect. The added elif current_platform.is_rocm() is itself the ROCm branch, between XPU and the Triton MXFP4 else (hip-guards.patch:42). With use_fp4=True, CuTeDSL unavailable, XPU=False, and ROCm=True, it raises RuntimeError. It cannot continue into that else, the MXFP4 return, or the separate FP8 path. Execution of the actual patched function confirmed that neither kernel mock was called. Config gates are unnecessary for this guard to work. The separate CuTeDSL precedence issue below does not substantiate Qwen's fallthrough claim.

2. Compress placement (qwen-draft.md:12): incorrect. The guard is the first executable statement in FusedKVCompressNormRopeInsertIndexerTritonKernel.__call__ after its signature (hip-guards.patch:8 and hip-guards.patch:12). It raises before constructing the LaunchSpec or evaluating strides/metadata. This is intentional failure, not an incorrect early return. CUDA+FP4 and ROCm+FP8 retain their original kernel selection. The kernel_launcher decorator is unchanged; stub execution validates the method body, not real decorator/runtime integration.

Qwen's MAJOR warmup finding is also false: return [] immediately exits the method (hip-guards.patch:33). I supplied self/config objects that raise on any attribute access; on ROCm the method returned [] without touching them. Other registered kernels may still warm up, as intended. The dispatcher error already names its function, use_fp4=True, ROCm, the PTX instruction, and the aiter replacement (hip-guards.patch:49), so the generic-message complaint is unsupported.

**Answers to Qwen's five open questions**

1. NotImplementedError is appropriate for ROCm+FP4 K-store, including block_size==1. It matches the existing shuffled-FP4 rejection at vllm/models/deepseek_v41/common/ops/indexer_k_store.py:85. NotImplementedError also derives from RuntimeError; uniform exception types across unrelated launchers are optional. The new guard covers all nonempty block sizes, while the existing zero-token no-op cannot launch PTX. Contrary to Qwen's description, the new exception message does not contain the reader-layout claim; that wording appears in a comment.

2. No exact PTX helper line number is necessary in the dispatcher error. Line numbers drift; the instruction and named replacement provide useful context. Optionally include the stable helper name _fp32x2_to_fp4x2, already present in the adjacent comment.

3. Returning [] is intended and sufficient to stop the remaining work in get_warmup_keys. No extra return, else, or exception is needed. CUDA still receives keys. This prevents automatic warmup enumeration; it does not protect arbitrary direct calls to private kernel objects.

4. Future RDNA MXFP4 enablement must explicitly select a verified ROCm implementation, through aiter or a portable converter/kernel, and retain PTX only for a compatible CUDA backend. Config enablement alone must not remove the guards: fail cleanly until implementation and dispatch are ready. Validate packing, scales, ties, signed zero, saturation, nonfinite inputs, and end-to-end Q/K cache compatibility against the CUDA contract. A portable helper alone does not establish portability of every surrounding kernel.

5. Keep the 288-wide guard now. This patch already includes Guard E (hip-guards.patch:72), making Qwen's question stale. It rejects nonempty ROCm uint8/288 calls before kernel selection, preserves CUDA/288 and ROCm/528/584 selection, and preserves the empty-input no-op. The ROCm latent-path conclusion holds, with the architecture correction below.

**Additional findings**

- P2, CuTeDSL can bypass Guard A: hip-guards.patch:42 places it after the existing if has_cutedsl() at vllm/models/deepseek_v4/common/ops/fused_indexer_q.py:618. In the pinned revision, has_cutedsl() only checks whether cutlass is installed (vllm/utils/import_utils.py:702); it does not require CUDA. A ROCm environment with that package can therefore import/call the NVIDIA backend before reaching the new guard. I executed the actual patched dispatcher with ROCm=True and has_cutedsl=True, substituting a mock for the imported backend: it called the CuTeDSL mock once without raising. This is pre-existing backend selection, not fallthrough into Triton or FP8, and is not a regression for normal CuTeDSL-absent ROCm. Move the ROCm FP4 rejection before CUDA backend selection, or CUDA-gate that selection. Add this regression case; repro.py:187 forces has_cutedsl=False and misses it.

- P3, SM100-only rationale is inaccurate: hip-guards.patch:67 and hip-guards.patch:77 call the 288-byte record SM100-only; README.md:114 says kv_mxfp8 requires family(100). But _use_v41_mxfp8_kv_record also returns is_ampere() on CUDA (vllm/models/deepseek_v41/attention.py:203). The Ampere package explicitly uses the 288-byte NVFP4 record (vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py:11). Correct the added comments/error and README to distinguish the PTX implementation from the record format. ROCm still returns False before the Ampere check, so the ROCm selectability conclusion and Guard E remain valid.

- P3, overbroad wording: hip-guards.patch:91 says ROCm readers only implement FP8 despite naming a ROCm MXFP4 aiter implementation immediately afterward. Qualify this as the generic shuffled-cache readers/layout. Similarly, hip-guards.patch:45 should describe this PTX implementation as unavailable on ROCm instead of asserting that no ROCm equivalent exists. README.md:188 already uses more defensible wording about an unverified portable replacement.

- P2, incomplete delivered regression package: README.md:23 and README.md:220 require test_fused_indexer_q_hip_guards.py, absent from this review directory. The supplied repro needs an external unpatched clone (repro.py:40) and demonstrates the old defect; it is not the patched regression suite. Supply the matching test and usable filenames/commands. Qwen's 26-test claim describes an older package; README's 33-test result is author-reported, not independently reproduced from these four files. Also correct three patched files to four at README.md:242.

No additional blocking regression was found in the five added predicates. Direct private kernel/helper invocation remains outside this entry-point hardening patch; the helper itself is not made portable.

**Independent validation and limits**

- The local checkout HEAD matches the stated pin exactly, its status is clean, and git apply --check succeeds for this patch.

- The supplied unpatched repro passes all 11 checks against that checkout.

- All four diffs applied in memory with exact context matching; all four resulting Python sources compile. The checkout was not modified.

- The real patched function bodies pass 27 stub behavior cases: dispatcher FP4/FP8 on both platforms; warmup exit and CUDA keys; compress selection; K-store FP4/FP8 with block sizes 1 and 16; all three packed widths on both platforms; and empty-input no-ops in both store entry points. Guard exceptions name e2m1x2, and rejected cases launch no mocked kernel.

- A separate adversarial case confirms the CuTeDSL ordering gap. No real torch/vLLM imports, kernel_launcher integration, Triton compilation, GPU numerics, or RDNA/CDNA4 execution were performed. The inspected config rejects RDNA MXFP4 (vllm/v1/attention/backends/mla/indexer.py:77), while the ROCm V4/V4.1 overrides call aiter (vllm/models/deepseek_v4/amd/rocm.py:2060; vllm/models/deepseek_v41/amd/rocm.py:624 and :649). These support treating the patch as latent-path hardening. Real ROCm import/direct-call checks and a CDNA4+aiter model smoke remain necessary before claiming hardware verification.

VERDICT: APPROVED WITH NOTES — before integration, cover CuTeDSL precedence, supply the matching regression suite, and correct architecture/layout wording; require ROCm/CDNA4 smoke results before claiming hardware verification.
