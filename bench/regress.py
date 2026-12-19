#!/usr/bin/env python3
"""Compare JSONL benchmark records against an explicitly selected baseline."""
import argparse
import datetime as dt
import json
import platform
from pathlib import Path

SLOWER_IS_WORSE={'pp_tok_s':False,'tg_tok_s':False,'throughput':False,'s_it':True,'ttft':True,'tpot':True,'peak_vram_gb':True}
def rows(path):
    result=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        try: result.append(json.loads(line))
        except json.JSONDecodeError: continue
    return result
def key(row):
    c=row.get('cell',{}); return tuple(c.get(k) for k in ('engine','backend','model','quant','ctx','batch'))
def eligible(row):
    corr=row.get('correctness',{}).get('status')
    return row.get('status') in ('ok','pass') and corr in ('pass','no-reference',None)
def latest_green(path):
    found={}
    for r in rows(path):
        if r.get('metrics_mean') and eligible(r): found[key(r)]=r
    return found
def compare_files(current,baseline,outdir):
    base=latest_green(Path(baseline)); fresh=latest_green(Path(current)); hits=[]
    for k,now in fresh.items():
        old=base.get(k)
        if not old: continue
        for metric,slower in SLOWER_IS_WORSE.items():
            before=old.get('metrics_mean',{}).get(metric); after=now.get('metrics_mean',{}).get(metric)
            if isinstance(before,(int,float)) and isinstance(after,(int,float)) and before:
                pct=(after-before)/before*100
                if (pct>5 if slower else pct < -5): hits.append((k,metric,before,after,pct,now))
    bad_correct=[r for r in rows(Path(current)) if r.get('status')=='correctness-fail' or r.get('correctness',{}).get('status')=='fail']
    if not hits and not bad_correct: print('No regression detected.'); return False
    print('🔴 REGRESSION')
    lines=['# Benchmark regression report','',f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}",'','| Cell | Metric | Before | After | Change |','|---|---:|---:|---:|---:|']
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

