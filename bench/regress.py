#!/usr/bin/env python3
"""Compare JSONL benchmark records against an explicitly selected baseline."""
import argparse
import datetime as dt
import json
import math
import platform
from pathlib import Path

SLOWER_IS_WORSE={'pp_tok_s':False,'tg_tok_s':False,'throughput':False,'s_it':True,'ttft':True,'tpot':True,'peak_vram_gb':True}
def rows(path):
    result=[]; invalid=[]
    for number,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip(): continue
        try:
            row=json.loads(line)
            if not isinstance(row,dict): raise ValueError('row is not an object')
            result.append(row)
        except (json.JSONDecodeError,ValueError) as exc:
            invalid.append(f'{path}:{number}: {exc}')
    if invalid:
        raise ValueError('invalid JSONL: '+'; '.join(invalid))
    return result
def finite_metric(value):
    return type(value) in (int,float) and math.isfinite(value) and value>0
def stack_key(row):
    stack=row.get('stack') or {}
    return tuple(stack.get(k) for k in ('gpu','rocm','driver','torch','vllm','llama_cpp','python'))
def key(row):
    c=row.get('cell',{}); return tuple(c.get(k) for k in ('engine','backend','model','quant','ctx','batch'))
def eligible(row):
    corr=row.get('correctness',{}).get('status')
    return row.get('status') in ('ok','pass') and corr=='pass'
def latest_green(path):
    found={}; problems=[]
    for r in rows(path):
        if r.get('metrics_mean') and eligible(r):
            k=key(r)
            if k in found: problems.append(f'duplicate correctness-pass aggregate cell {k} in {path}')
            else: found[k]=r
    return found,problems
def compare_files(current,baseline,outdir):
    try:
        current_rows=rows(Path(current)); baseline_rows=rows(Path(baseline))
    except (OSError,ValueError) as exc:
        print(f'🔴 REGRESSION: {exc}'); return True
    base,base_problems=latest_green(Path(baseline)); fresh,fresh_problems=latest_green(Path(current)); hits=[]; problems=base_problems+fresh_problems
    if not fresh: problems.append('no correctness-pass aggregate rows in current results')
    if not base: problems.append('no correctness-pass aggregate rows in baseline')
    for k,now in fresh.items():
        old=base.get(k)
        if not old:
            problems.append(f'missing baseline cell {k}'); continue
        if stack_key(now)!=stack_key(old):
            problems.append(f'incomparable stack for {k}: {stack_key(old)} != {stack_key(now)}'); continue
        metrics=set(old.get('metrics_mean',{})) | set(now.get('metrics_mean',{}))
        if not metrics & set(SLOWER_IS_WORSE):
            problems.append(f'no known comparable metrics for {k}: {sorted(metrics)}'); continue
        for metric in sorted(metrics & set(SLOWER_IS_WORSE)):
            before=old.get('metrics_mean',{}).get(metric); after=now.get('metrics_mean',{}).get(metric)
            if not finite_metric(before) or not finite_metric(after):
                problems.append(f'missing/non-finite metric {metric} for {k}'); continue
            pct=(after-before)/before*100
            slower=SLOWER_IS_WORSE[metric]
            if (pct>5 if slower else pct < -5): hits.append((k,metric,before,after,pct,now))
    bad_correct=[r for r in current_rows if r.get('status')=='correctness-fail' or r.get('correctness',{}).get('status')=='fail']
    if not hits and not bad_correct and not problems: print('No regression detected.'); return False
    print('🔴 REGRESSION')
    lines=['# Benchmark regression report','',f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}",'']
    if problems:
        lines+=['## Comparability / completeness problems','']+[f'- {problem}' for problem in problems]+['']
        for problem in problems: print(problem)
    lines+=['| Cell | Metric | Before | After | Change |','|---|---:|---:|---:|---:|']
    for k,m,b,a,p,_ in hits:
        desc=' / '.join(map(str,k)); print(f'{desc}: {m} {b} -> {a} ({p:+.2f}%)')
        lines.append(f'| {desc} | {m} | {b:.4g} | {a:.4g} | {p:+.2f}% |')
    if bad_correct:
        lines+=['','## Correctness failures','']
        for r in bad_correct: lines.append(f"- {key(r)}; log directory: results/logs; reproduce: `{r.get('command','')}`")
    outdir=Path(outdir); reportdir=outdir/'regressions'; reportdir.mkdir(parents=True,exist_ok=True)
    report=reportdir/f"{dt.date.today().isoformat()}-{platform.node() or 'unknown'}-regression.md"
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8'); print(f'Report: {report}')
    return True
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('current'); ap.add_argument('baseline'); ap.add_argument('--results-dir',default='results'); a=ap.parse_args()
    return int(compare_files(Path(a.current),Path(a.baseline),Path(a.results_dir)))
if __name__=='__main__': raise SystemExit(main())

