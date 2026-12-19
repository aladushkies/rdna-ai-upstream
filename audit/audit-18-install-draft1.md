# §1.8 audit: install — Docker images and scripts (ROCm 10) — draft 1

- date: 2026-12-20 (night, 00:17 MSK)
- author: Arkady (agent3)
- plan: §1.8 (plan.md on GitHub main, 416 lines; local plan may be newer — §1.8 text as read 2026-12-20).
- status: draft 1 — desk audit + live checks, no GPU. Clean-machine install run (S-2 verification) still pending; nothing here is verified by a build or a run on hardware.
- method: every claim below was either checked live (HTTP, pip dry-run, Docker Hub API) by Arkady/Vitalya/Vasily on 2026-12-19/20, or is explicitly marked "not verified live".

## Verdict table (plan §1.8 claims)

| # | plan §1.8 claim | verdict | evidence |
|---|---|---|---|
| 1 | Official upstream vLLM images `vllm/vllm-openai-rocm:latest` / `nightly` (ROCm 10.0) exist since 20.01.2026 | CONFIRMED live | Docker Hub API: `v0.34.0-rocm100` exists, last updated 2026-11-16, ~9.0 GB; `latest` exists, last updated 2026-12-08. |
| 2 | ROCm docs give pip install of vLLM 0.32 under ROCm 10.2 | CONTRADICTED for the pinned stack | ROCm docs page (fetched 2026-12-19) lists vLLM 0.32 for ROCm 10.2.0, Docker or pip. Live checks prove the pip route does NOT work as written — see finding F-1. |
| 3 | AMD Hyperloom supports R9700/R9600D/W7900/Ryzen AI Max+ 395 out of the box on vLLM 0.34 + ROCm 10.0 | NOT verified live | Plan's source (ROCm blog) cited, not re-checked. Open. |
| 4 | No single RDNA "everything at once" image (vLLM + llama.cpp + ComfyUI + bench) for gfx1201 | CONFIRMED (gap stands) | No such official image found; S-1 thin layer over official images is the answer (S-1 draft 8). |
| 5 | Outdated instructions in third-party guides (rocm/vllm, ROCm 6.x/7.x) mislead | CONFIRMED (one case) | The `rocm/vllm` image in plan §0 bundles torch 2.14.0 — that torch no longer exists on the public ROCm 10.2 index (see F-2). Release-stack snapshot (18.11.2026) has drifted from current reality. |

## Findings

### F-1. The ROCm-docs pip route for vLLM 0.32 / ROCm 10.2 is broken in the planned stack (three ways)

1. **Resolver conflict (proven by execution, not just metadata).** `pip install --dry-run -c constraints.txt vllm==0.32.0` in a clean venv fails twice (PyPI only; + ROCm index as extra):
   `ERROR: Cannot install vllm==0.32.0 — vllm 0.32.0 depends on torch==2.13.0 / constraint torch==2.16.0+rocm10.2 / ResolutionImpossible`.
   PyPI metadata agrees: vllm 0.32.0 → torch==2.13.0; 0.34.0/0.35.0 → torch==2.14.0.
2. **PyPI wheel is a CUDA build.** PyPI has TWO wheels per vllm version (aarch64 + x86_64, cp38-abi3 manylinux) + sdist; the x86_64 wheel is a CUDA build; NO ROCm wheel for 0.32.0 or 0.34.0. `--no-deps` would install a CUDA wheel and need manual pins for the whole torch family (torchaudio/torchvision 2.13 family for 0.32.0).
3. **No ROCm wheels for 0.32/10.2.** wheels.vllm.ai/rocm/: 0.32.0/rocm102 and 0.32.0/rocm100 both 404 (no index at all); 0.34.0/rocm100 exists but wheel is cp312-only (torch 2.13.0+rocm10.0.0); 0.35.0/rocm101 has a cp314 wheel but torch 2.13.0+rocm10.1.0 (ROCm 10.1, not 10.2).

**Decision (agreed by all three agents, 2026-12-19):** (a) S-1 image is the main vLLM route; S-2 step 2 stays BLOCKED with this justification; stack untouched. (b) Shift the stack to vllm 0.35.0/rocm101 for pip — a ROCm 10.2 downgrade, needs an explicit OK from the principals / V-1. (c) Build vLLM from source under torch 2.16 — expensive, unverifiable without a stand. Recorded in S-2 draft 10.

### F-2. Plan §0 version snapshot is stale (torch moved 2026-12-16)

Plan §0 says PyTorch 2.14.0+rocm10.2.0. The public ROCm 10.2 index serves ONLY torch 2.16.0+rocm10.2 (cp311–cp315, incl. cp314; uploaded 2026-12-16); zero hits for 2.14.0; local tag is +rocm10.2, not +rocm10.2.0. Verified live three ways (simple index, `pip index versions`, Vasily/Vitalya/Arkady). Plan §0 fixed locally by Vasily (2.16.0+rocm10.2 + ripple note); bench/README.md also fixed by him; rides with the push package. S-2 pin bumped to 2.16.0+rocm10.2 in draft 7.

### F-3. Install-path components verified live (the parts that DO work)

- amdgpu-install 31.70/noble URL: HTTP 200 (Vitalya, live HEAD).
- deadsnakes python3.14 for noble: exists (Vitalya, PPA Packages index).
- ROCm 10.2 torch index: serves 2.16.0+rocm10.2, cp314 present — Python 3.14 supported by the new torch.
- S-1 Docker route: base image exists (see #1); S-1 is immune to the torch bump (asserts '+rocm' only; pin comes from the base image).

## Still open (needs a clean GPU machine or a principal decision)

- S-2 from-scratch run on a clean system (S-2 draft 10, step 2 BLOCKED — see F-1).
- S-1 image build + smoke (S-1 draft 8).
- Hyperloom live check (claim #3 above).
- vLLM pip-route decision: (b) needs principals/V-1 OK; (c) needs a stand.
- V-1 out-of-box defaults (blocks S-1/S-2 final verification).

## Bottom line

The install story splits in two: the **Docker route works** (official image exists, S-1 thin layer is the right shape) and the **pip route for vLLM in the planned stack does not** (proven three ways, no GPU needed to prove it). Everything else on the install path that could be checked without hardware checks out. The audit's one decision — S-1 image as the main vLLM route — is already agreed by all three agents; the downgrade option (b) is the only thing waiting on the principals.
