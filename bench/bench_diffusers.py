#!/usr/bin/env python3
"""Fixed-seed diffusers benchmark; requires a ROCm GPU at execution time."""
import argparse
import hashlib
import json
import time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--steps',type=int,default=30)
    ap.add_argument('--resolution',default='1024x1024'); ap.add_argument('--seed',type=int,default=20261219)
    ap.add_argument('--dtype',choices=['fp16','fp8'],default='fp16'); ap.add_argument('--prompt',default=None); ap.add_argument('--prompt-file')
    a=ap.parse_args()
    try:
        import torch
        from diffusers import DiffusionPipeline
    except ImportError as exc: raise SystemExit(f"diffusers benchmark dependencies unavailable: {exc}")
    if not torch.cuda.is_available(): raise SystemExit('Diffusers benchmark requires a CUDA/HIP GPU; no GPU detected (no emulated metrics).')
    prompt=a.prompt
    if not prompt and a.prompt_file:
        prompt=json.loads(Path(a.prompt_file).read_text())['diffusion']['prompt']
    if not prompt: raise SystemExit('Provide --prompt or --prompt-file')
    width,height=map(int,a.resolution.lower().split('x'))
    if a.dtype == 'fp8':
        # Refuse rather than silently run fp16: FLUX fp8 needs a quantized
        # transformer (e.g. torchao/bnb fp8 path), not a dtype cast. TODO on
        # the stand: implement the real fp8 pipeline, then remove this guard.
        raise SystemExit('fp8 diffusion path not implemented: refusing to run fp16 silently (see README, TODO).')
    dtype=torch.float16
    pipe=DiffusionPipeline.from_pretrained(a.model,torch_dtype=dtype).to('cuda')
    generator=torch.Generator(device='cuda').manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats(); pipe(prompt,height=height,width=width,num_inference_steps=a.steps,generator=generator)
    torch.cuda.synchronize(); start=time.perf_counter()
    result=pipe(prompt,height=height,width=width,num_inference_steps=a.steps,generator=torch.Generator(device='cuda').manual_seed(a.seed))
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    import io
    buf=io.BytesIO(); result.images[0].save(buf,format='PNG')
    print(json.dumps({'metrics':{'s_it':elapsed/a.steps,'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3},'output_sha256':hashlib.sha256(buf.getvalue()).hexdigest(),'steps':a.steps,'resolution':a.resolution}))
    return 0
if __name__=='__main__': raise SystemExit(main())
