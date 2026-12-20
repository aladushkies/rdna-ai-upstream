# rdna-ai-upstream

Radeon RDNA3/4 fast in AI software. Work accumulates and is tested in this
repository first; upstream submission is one reviewed package at the end, not
incremental PRs (Mikhail's 2026-12-20 rule in `plan.md`).

Status on 2026-12-20: desk audits, patch candidates, CPU-only validation and
qualification/report-acceptance tooling are in place. Physical RX 7800 XT,
RX 9070 XT and RTX 5070 Ti correctness, performance and parity remain
`NOT_RUN`; no speedup or upstream merge is claimed yet.

- `plan.md` — project plan and the no-incremental-PR amendment
- `audit.md` — phase 0 audit and §1.9 PyTorch gates
- `bench/` — benchmark and §1.9 qualification harness
- [CPU-only patch validation](patches/README.md) — 13 desk checks against
  pinned upstream sources, including the bundled CK source-stack slice
- `THIRD_PARTY_NOTICES.md` — upstream fixture/patch attribution; root license
  choice is still an owner decision

Working rules: audit first, measure before fixing, accumulate locally,
cross-review before the final upstream package, and never label desk evidence
as hardware verification.
