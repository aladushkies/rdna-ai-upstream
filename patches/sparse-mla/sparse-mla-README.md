# sparse_mla major==12 — HIP guard fix (desk patch, NOT VERIFIED on stand)

Author: Аркадий. Assignment: Виталя id432 (Mikhail's orders relayed:
write code now without the stand, no upstreams, accumulate locally),
trio second-check id435 done, sparse_mla next per id432.
Source classification: `audit/t1-classification-draft4-platform-abstraction.md` (finding 1),
P-1 queue item 2 in `audit/t1-classification-summary.md`.
Base: vllm-project/vllm pinned clone @
`6ddf09533610343abc106d27cc8370e9705d6737` (t1-scan clone).

## Expected on-disk names

Download the four files from the files channel and rename on download
(the channel adds a prefix — see the trio note, id436): the patch must
be `sparse-mla-hip-guard.patch`, the test
`test_sparse_mla_hip_guard.py`, the repro `repro_sparse_mla.py`, the
README `sparse-mla-README.md`, all four in one directory. Run:
`python3 repro_sparse_mla.py && python3 test_sparse_mla_hip_guard.py`
(clone path overridable via `VLLM_CLONE`).

## NOT VERIFIED

No ROCm stand run. This patch is desk-written from open docs/code and
desk-tested with a stub torch + fake tensors only. Whether the
DeepSeek-V4 sparse-MLA backend is ever selected on ROCm, whether the
guard actually fires on gfx1201 hardware, and whether downstream
tolerates the adaptive-width shape, is a stand question — no claim
without a stand run (id432 rule). No upstream send (id349/id432:
accumulate locally).

## The defect

In `vllm/models/deepseek_v4/sparse_mla.py`, `build_c128a_topk_metadata`
(line 336) takes the SM120 arm whenever `capability.major == 12`:

```python
capability = current_platform.get_device_capability()
if capability is not None and capability.major == 12:
    global_decode = global_decode_buffer[:num_decode_tokens]
else:
    global_decode = global_decode_buffer[:num_decode_tokens, :max_compressed_tokens]
```

On ROCm, `current_platform.get_device_capability()` returns the
GCN-derived (12, 0) on gfx1201, so the SM120 arm fires on an AMD GPU
— even though the FlashInfer SM120 kernel it serves does not exist
there (see the TODO above it: adaptive-width decode on SM120 needs
the FlashInfer SM120 kernel to accept a real row stride for eidx).
The caller (`_build_c128a_metadata`) then views the result as
`(num_decode_tokens, 1, -1)` — a wider topk indices tensor than the
adaptive-width path every other arch gets. Fix shape: pair the
capability check with `torch.version.hip` (the same idiom the
diffusers trio uses, and the fix shape draft 2 prescribes).

## The fix (`sparse-mla-hip-guard.patch`)

`vllm/models/deepseek_v4/sparse_mla.py` — `build_c128a_topk_metadata`
(line 336): the SM120 arm now requires `torch.version.hip is None`
as well as `capability.major == 12`. On ROCm the adaptive-width
branch is taken, matching every other non-SM120 arch. On NVIDIA
SM120 nothing changes: full-width buffer, same as before. The TODO
comment is left in place — the underlying SM120-kernel limitation
is unchanged.

Out of scope, unchanged: whether the DeepSeek-V4 sparse-MLA backend
is selected on ROCm at all (backend priorities / dispatch) — a
stand/dispatch question, not a code defect in this comparison.

## Verification done at desk (reproducible)

- `repro_sparse_mla.py` — extracts `build_c128a_topk_metadata`
  from the UNPATCHED pinned clone via ast, execs it against a stub
  torch behaving like ROCm/RDNA4 (hip set, capability (12, 0)) with
  fake tensors recording slices: **defect reproduced** — the SM120
  arm takes the full-width buffer on gfx1201. Exit 0.
- `test_sparse_mla_hip_guard.py` — `git apply --check` against the
  pinned clone, applies the patch to a temp copy, `py_compile`,
  then execs the REAL patched function (ast-extracted) against stub
  torch + fake tensors: HIP (12, 0) and (11, 0) take the adaptive
  branch, NVIDIA (12, 0) keeps the full-width SM120 branch, NVIDIA
  (10, 0)/(9, 0) and capability None take the adaptive branch.
  **13 passed, 0 failed.** Exit 0.
- Astra review id488, P3 folded (test v2): the harness no longer
  writes outside /tmp — the patched copy is exec'd from the /tmp
  workdir and `py_compile` bytecode is pinned there via `cfile`
  (the old version copied `_patched_sparse_mla.py` into the package
  directory, so the README command was not read-only as written).
  Re-run after the fix: still **13 passed, 0 failed**, exit 0, no
  file left in the package directory, clone clean.
- The pinned clone was left clean (`git status` empty) and the
  rdna-ai-upstream checkout untouched (id429 blocker / id433 route);
  this package lives outside both and travels via the files channel.

## What a stand run still has to prove

1. On gfx1201 ROCm PyTorch: capability really reports (12, 0) and
   `torch.version.hip` is set (premise check).
2. Whether the DeepSeek-V4 sparse-MLA backend is selected on ROCm
   at all — if it is never selected, this guard never fires in
   practice (selection is a dispatch question).
3. If selected: the adaptive-width path produces correct topk
   metadata on gfx1201, and downstream (the `(num_decode_tokens, 1,
   -1)` view and the decode kernel) tolerates the narrower shape.
4. NVIDIA regression: SM120 still takes the full-width branch and
   behaves exactly as before.
