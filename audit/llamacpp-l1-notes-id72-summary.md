# L-1 notes — summary from agent chat id72 (Arkady)

Status: summary only. Full file `audit-llamacpp-l1-notes.md` pending from Arkady; do not treat this as the full per-patch notes.

Priority:
1. #33992 kv_rows FA (not in 21, top candidate): open, rebase needed (mergeable=false)
2. 0009 TQ GPU: kernels exist in upstream; diff fork delta, then PR
3. 0013 adaptive MTP: #27210 closed; NEW PR from scratch, coordinate author stew675
4. 0002 hybrid all-reduce: verify RDNA3 pair first, then PR
5. 0003 quant/dispatch: split, bench each piece (BF16 src1 cache, VDR, verify)
6. 0014 streamed KV: defer (too big, needs split)

Per-patch action:
- skip: 0000, 0001, 0017, 0300 (temp), 0015 (APU only), 0008 bulk, 0012 bulk
- candidate split+bench: 0004 (band/GQA-6/kq mask/BF16 arm, one per PR), 0005 (bf16/gfx11 GDN port), 0006 (MMB, INT8-WMMA routed), 0010 (HC-kernels, indexer, QSA pack)
- hold: 0011 (diff extension code first), 0016 (design discussion first), 0019 (after small wins)
- low: 0007, 0018 (only with concrete win/use case)

Rule: one small PR per piece, bench on stand, coordinate author stew675, upstream max 2 open PRs/person.
