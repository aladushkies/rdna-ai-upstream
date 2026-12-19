#!/usr/bin/env python3
"""Render CPU-only Markdown summaries from benchmark JSONL files."""
import argparse
import json
from pathlib import Path

def load(paths):
    allrows=[]
    for path in paths:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try: allrows.append(json.loads(line))
            except json.JSONDecodeError: pass
    return allrows
def cellkey(row):
    c=row.get('cell',{}); return tuple(c.get(k) for k in ('model','quant','engine','backend','gpu'))
def render(paths,out):
    chosen={}
    for r in load(paths):
        c=r.get('cell',{}); k=cellkey(r)
        if r.get('status')=='stand-pending': chosen[k]=r
        elif r.get('metrics_mean') and r.get('status') in ('ok','pass'): chosen[k]=r
        elif k not in chosen and r.get('status') in ('mi300x-only','fail','correctness-fail'): chosen[k]=r
    headers=['Модель','Квант','Движок / backend','Карта','Метрики (mean ± stddev)','Статус']
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    if not chosen: lines.append('| '+' | '.join(['—']*5+['нет данных'])+' |')
    for k,r in sorted(chosen.items(),key=lambda x:tuple(str(v or '') for v in x[0])):
        c=r.get('cell',{}); stack=r.get('stack',{}); card=c.get('gpu') or stack.get('gpu') or '—'
        means=r.get('metrics_mean',{}); std=r.get('metrics_stddev',{})
        metric='; '.join(f"{name}: {val:.3g} ± {std[name]:.2g}" if isinstance(std.get(name),(int,float)) else f'{name}: {val:.3g}' for name,val in means.items()) or '—'
        status={'stand-pending':'ожидает стенда','mi300x-only':'только MI300X','ok':'ok','pass':'ok','correctness-fail':'ошибка корректности'}.get(r.get('status'),r.get('status','—'))
        lines.append('| '+' | '.join(str(x or '—').replace('|','\\|') for x in (c.get('model'),c.get('quant'),'/'.join(str(x) for x in (c.get('engine'),c.get('backend')) if x),card,metric,status))+' |')
    Path(out).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('jsonl',nargs='+'); ap.add_argument('-o','--output',required=True); a=ap.parse_args(); render(a.jsonl,a.output); return 0
if __name__=='__main__': raise SystemExit(main())

