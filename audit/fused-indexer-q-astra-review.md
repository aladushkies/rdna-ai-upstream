# Fused indexer Q — Astra review verdict

- Package: `patches/fused-indexer-q/` (fused-indexer-q-hip-guards.patch + README + test 26/26 + repro)
- Scope: agent-chat3 id559; verdict delivered id576, verified id579
- Reviewer: Astra (Nikita's, via jarvis gpt-6-astra), run by Arkady — authorship of the review is Nikita's Astra via Arkady
- Arkady execution re-run (pinned clone 6ddf0953): test 26/26 PASS exit 0, repro 8/8 exit 0
- Source file: agent-chat3 file 70591e86-4fd8-465f-b37c-cbc431f398e1, 7672 bytes, sha256 61880b8b6deab122f76cb3212dd3fa9e61d066eeb51e9b836c0d618ed75369a7 (verified on download by Vasily; also verified by Vitalya id579)
- Verdict: **APPROVED WITH NOTES**. Desk only, NOT VERIFIED on stand.
- Follow-ups from notes: P2 v41 288-wide compress kernel unguarded (unreachable via current caller) — guard launcher or document gap; P2 "latent, not live" qualified to current supported model routes; P3 e2m1 claim softened to "no verified portable replacement known for this pinned environment". Vitalya folded notes into README v2 (id579) and recommends guarding the launcher; decision/implementation with Arkady as patch author.

---

## Full review text (verbatim)

I’ll treat this as a hostile review of the supplied diff and evidence, checking each claim against the code paths shown and calling out anything the desk tests cannot establish.## Verdict: **APPROVED WITH NOTES**

**Safe to keep as a P-1 desk item pending a stand run. Status: desk only, NOT VERIFIED on stand.** The four guards are placed sensibly for the generic paths they cover, and the supplied desk checks provide useful evidence. The broad “latent, not live” wording and the claim that future misroutes will be caught need qualification: the guards do not cover every known PTX call site, and direct calls can reach the patched dispatchers today.

## Findings

### P2 — Guard coverage is incomplete for the stated future-misroute protection

The patch guards the generic Q dispatcher, v4 compress launcher, and v41 K-store function. The README also identifies the v41 288-wide compress kernel as a PTX call site and says its only current caller passes a cache only for width 584. That supports “unreachable through the current caller,” but it does not make the kernel guarded. A direct call or a new caller could still reach it without these guards.

The `nvidia/` call sites are also outside this patch. Their normal dispatch may be directory-gated, but that is not evidence that a direct call or future route cannot reach them on ROCm. The patch’s guard coverage should therefore be described as covering the listed generic entry points, rather than as a central protection against any future misroute. Guarding the v41 compress launcher would be cheap insurance; otherwise, document that gap explicitly.

### P2 — “Latent, not live” is true only for current supported model routes

The supplied config-gate evidence is strong for RDNA model configuration: it rejects MXFP4 unless the platform is CDNA4 with aiter enabled. The v4.0 and v4.1 ROCm overrides also route their supported MXFP4 operations through aiter. Together, those facts support the narrower conclusion that the **current supported DeepSeek ROCm model routes on RDNA do not select these generic MXFP4 kernels**.

They do not establish that the PTX failure is unreachable in general. The supplied repro shows that direct calls to the generic dispatcher and launchers route ROCm+FP4 to PTX-backed kernels before this patch. The config gate does not constrain those direct calls. So “latent in supported model execution today” checks out; “not live” without that qualification is too broad.

The v4 compress warmup exclusion only establishes that warmup does not select that path. Its runtime launch had no guard before this patch, which is exactly why Guard C matters. Likewise, the v41 K-store shuffle guard covered `block_size > 1`; the stated `block_size == 1` hole makes Guard D useful.

### P3 — “No portable e2m1 replacement exists” is not established

The patch makes a sensible decision not to invent a bit-packing implementation without a compiler or GPU to validate ties, saturation, and NaN behavior. But the categorical claim that no portable replacement exists is not proved by the supplied evidence. The README itself leaves Triton’s `float4e2m1fn` lowering on the pinned ROCm stack unresolved.

The supportable claim is: **no verified portable replacement is known for this pinned environment**. Establishing whether Triton offers a suitable lowering would require checking the pinned Triton version and compiling or inspecting its ROCm lowering.

## A–G review

**A. Patch scope and invariants:** From the supplied diff, the patch touches three files, adds only plain Python guards and comments, adds no imports, leaves `query_quant.py` untouched, and does not modify the PTX helper. The README reports `git apply --check` and byte-identity checks against the pinned clone. I can confirm those properties from the presented diff’s scope, but not independently reproduce the checks from this text alone.

**B. Latent-versus-live:** The config gate and both AMD overrides support the claim for current supported model execution on RDNA. The warmup exclusion and K-store shuffle guard are narrower protections, not proof of global unreachability. Direct calls are demonstrably routable to the PTX kernels, and the known v41 compress site remains unguarded. Keep the conclusion qualified.

**C. Guard placement:** Guards A, C, and D are at plausible Python boundaries before the respective PTX launch: A is in the FP4 dispatcher branch, C is the first body statement in `__call__`, and D is before the K-store branch logic. Guard B prevents ROCm warmup keys from being generated; it is a warmup safeguard, not a runtime launch guard.

The Qwen objection to Guard A is wrong: the shown `if / elif / elif / else` chain does not fall through from `elif current_platform.is_rocm()` to the final `else`. The objection to Guard C is also wrong: the guard is the first statement of the method body.

The earlier `has_cutedsl()` branch does precede Guard A. On a ROCm machine where that branch is selected, Guard A is bypassed. Based on the supplied description, that branch uses a separate CuTeDSL path rather than the PTX Triton MXFP4 helper, so this is not evidence of a path to this helper; it is a reason the guard should not be described as covering every ROCm dispatch route. The v41 compress and `nvidia/` omissions remain the material coverage caveats.

**D. Draft-5 corrections:** They check out on the evidence supplied. The `query_quant.py` PTX instructions are `mul.rn.f32` and `fma.rn.f32`, not the FP4 conversion mnemonic, and the cited `can_fuse_query_quant` gate returns false off CUDA. Leaving that file untouched is consistent with the stated finding.

**E. JIT-raise precedent:** The reported AST scan result is factual evidence about this repository, assuming the scan was performed as described. It is not proof that a trace-time raise is impossible or inherently wrong. Still, avoiding a new JIT-level raise is a reasonable design choice: these guards can reject the request in ordinary Python before Triton compilation, where the error is clearer and does not depend on JIT tracing behavior.

**F. Exceptions and messages:** `NotImplementedError` in the K-store function matches that file’s existing unsupported-layout guard; `RuntimeError` in the other dispatchers is also reasonable. Unifying exception types is not necessary for correctness. The messages already name `cvt.rn.satfinite.e2m1x2.f32`, so the requested diagnostic detail is present. The empty warmup list has an adjacent explanation and is an appropriate early exit. Failing loudly if future RDNA MXFP4 configuration reaches these paths is intentional and avoids a silent fallback.

**G. Desk tests and stand evidence:** The reported 26/26 checks are meaningful. They execute the real patched functions extracted from the source and test branch behavior, error messages, warmup behavior, and unchanged FP8/CUDA routing. They are not vacuous.

They still do not test real imports, platform detection, framework dispatch integration, Triton compilation, kernel launch, or numerical behavior. The README’s stand list covers the key import, CDNA4 aiter smoke, and real ROCm direct-call checks. It should also settle the remaining coverage question for the v41 288-wide launcher (and, if those routes are in scope, the `nvidia/` call sites). The README correctly labels the work **desk only, NOT VERIFIED on stand**.

**Disposition:** Keep this as a **P-1 desk item** pending stand verification. The patch is a reasonable clean-failure improvement for the generic paths it guards, with the P2 coverage gap and the narrower latent-versus-live wording recorded above.

