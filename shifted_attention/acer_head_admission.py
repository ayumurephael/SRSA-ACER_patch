"""Validate BF16 full diagnostic readout incl. signed lag / G1 / PMA VJP on the actual GPU.

torchrun --standalone --nproc_per_node=6 -m shifted_attention.acer_head_admission --output DIR
Writes an independent receipt per rank; intentionally no inter-rank collectives for this test.
"""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from .acer_slot import slot_attention
from .config import SlotACERConfig
from .model import SRSAACER


def check(device, seed):
    torch.manual_seed(seed)
    # Deterministic public fixture, no training data. The head still uses full production D/H.
    cfg=replace(SlotACERConfig(),blocks=1,acer_channel_tile=2,acer_query_tile=11)
    m=SRSAACER(cfg).to(device).eval()
    with torch.no_grad():m.acer_lag.normal_(std=.15)
    H=torch.randn(2,3,37,512,device=device,requires_grad=True)
    mask=torch.rand(2,3,37,device=device)>.15
    mask[1]=False
    mask[0,:,7]=False
    m0=mask.any(1); y=torch.randn(2,3,device=device)
    aweight=torch.randn(2,37,8,device=device)
    params={n:p for n,p in m.named_parameters() if n.startswith(('acer_','evidence_','point_affine','root_score'))}
    def run(backend):
        def read(*args, **kwargs):
            kwargs["backend"] = backend
            return slot_attention(*args, **kwargs)
        with patch('shifted_attention.acer_slot.slot_attention',side_effect=read) as dispatched:
            with torch.autocast('cuda',torch.bfloat16):
                e=m.evidence(H,mask,False)
                z,ok=m.root_from_evidence(H,e,mask)
                a=m.point_affine(e)
                loss=(a*aweight*m0[...,None]).sum()*.05+(y*z*ok).sum()
            grads=torch.autograd.grad(loss,(H,*params.values()))
        if not dispatched.called:
            raise RuntimeError('head bypassed the selected slot kernel')
        return dict(root_logits=z.detach(),point_logits=a.detach(),evidence=e.detach(),
                    **dict(zip(('H',*params.keys()),grads)))
    torch.backends.cuda.matmul.allow_tf32=False
    ref=run('dense')
    cand=run('triton')
    errors={}; fail=[]
    for n,t in ref.items():
        da=(t-cand[n]).float()
        absmax=da.abs().max().item(); rn=t.float().norm().item()
        rel=da.norm().item()/max(rn,1e-6)
        ok=(torch.isfinite(da).all().item() and ((absmax<=1e-5) if rn<1e-6 else (rel<=.02)))
        errors[n]=dict(relative_l2=rel,max_abs=absmax,reference_norm=rn,passed=ok)
        if n=="evidence_pool.attention.k_proj.bias":
            # This parameter is a softmax gauge, so BOTH gradients must be exactly
            # zero, not just close to one another after quantized cancellation.
            both_zero=(t.count_nonzero().item()==0 and cand[n].count_nonzero().item()==0)
            ok=ok and both_zero
            errors[n].update(passed=ok,analytically_zero_both=both_zero)
        if not ok:fail.append(n)
    return dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,device=str(device),gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),
                seed=seed,shape=list(H.shape),autocast='bf16',cases='shared-KV, 17 bins, empty sample, partial source, absolute query offsets',
                errors=errors,failed=fail,passed=not fail)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    rank=int(os.environ.get('LOCAL_RANK','0'));device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    args.output.mkdir(parents=True,exist_ok=True)
    result=check(device,17000+rank)
    out=args.output/f'head-bf16-rank-{rank}.json'
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(out,result['passed'],result['failed'],flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
