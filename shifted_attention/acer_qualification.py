"""Numerical admission of full-support ACER. python -m shifted_attention.acer_qualification --device cuda"""
import argparse
import json
from pathlib import Path

import torch
from .acer_kernel import acer_attention


def case(device,dtype,backend,c,u,p,d,r,start,all_empty=False,projection_bf16=False,singleton=False,normalization_mode='temporal_softmax'):
    b,h=2,8
    common=dict(device=device,dtype=dtype,requires_grad=True)
    q=torch.randn(b,h,c,u,d,**common)
    k,v=[torch.randn(b,h,p,d,**common) for _ in range(2)]
    if projection_bf16:
        # Exact StateLinear mixed-precision output contract: BF16 GEMM promoted
        # to FP32; ACER projections Q/K/V have no bias.
        q,k,v=(x.detach().bfloat16().float().requires_grad_() for x in (q,k,v))
    lag=(.2*torch.randn(h,2*r+1,**common)).detach().requires_grad_()
    rx=torch.rand(b,c,u,device=device)>.07
    ev=torch.rand(b,p,device=device)>.18
    rx[0,0,0]=True; ev[0,0]=True; ev[1]=False
    if all_empty: ev[:]=False
    if singleton: ev[:]=False; ev[0,p//2]=True
    args=(q,k,v,lag)
    g=torch.randn_like(q)
    if normalization_mode == "slot_channel_time":
        from .acer_slot import slot_attention

        def attention(q, k, v, lag, recv, evidence, first, *, backend):
            return slot_attention(q, k, v, recv, evidence, lag, first, backend=backend)
    else:
        attention = acer_attention
    ref=attention(*args,rx,ev,start,backend="dense")
    gr=torch.autograd.grad(ref,args,g)
    tst=attention(*args,rx,ev,start,backend=backend)
    gt=torch.autograd.grad(tst,args,g)
    errors={}
    for name,left,right in zip(("O","Q","K","V","lag"),(tst,*gt),(ref,*gr)):
        da=(left-right).double().detach()
        absolute=da.abs().max().item()
        rn=right.double().norm().item()
        rel=da.norm().item()/max(rn,1e-6)
        if rn<1.e-6:
            assert absolute < (1e-9 if dtype==torch.float64 else 1e-5),(name,absolute)
        else:
            assert rel < (1e-9 if dtype==torch.float64 else .02),(name,rel)
        errors[name]={"max_abs":absolute,"relative_L2":rel}
    assert tst[1].count_nonzero()==0 and gt[0][1].count_nonzero()==0
    if all_empty:
        assert all(t.count_nonzero()==0 for t in (tst,*gt))
    if singleton:
        assert all(t.count_nonzero()==0 for t in (gt[0],gt[1],gt[3]))
    if c>1 and p>2*r and not all_empty and not singleton:
        assert gr[-1].abs().min()>0
    return dict(shape=list(q.shape),keys=p,radius=r,query_start=start,empty=all_empty,
                projection_bf16=projection_bf16,singleton=singleton,errors=errors)


def audit(device, normalization_mode='temporal_softmax'):
    device=torch.device(device)
    torch.manual_seed(8361)
    torch.set_num_threads(1)
    dtype=torch.float64 if device.type=="cpu" else torch.float32
    backend="tiled" if device.type=="cpu" else "triton"
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
    results=[]
    for c,u,p,d,r,start,empty in ((3,91,113,64,8,5,False),(2,33,69,64,8,34,True),
            (2,21,83,64,8,43,False),(2,66,193,64,8,106,False),
            (1,1,1,64,0,0,True)):
        results.append(case(device,dtype,backend,c,u,p,d,r,start,empty,normalization_mode=normalization_mode))
    if device.type=="cuda":
        for single in (False,True):
            results.append(case(device,dtype,backend,4,35,87,64,8,12,projection_bf16=True,singleton=single,normalization_mode=normalization_mode))
    return dict(device=str(device),normalization_mode=normalization_mode,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                pytorch=torch.__version__,backend=backend,dtype=str(dtype),passed=True,cases=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--normalization-mode",choices=("temporal_softmax","slot_channel_time"),default="temporal_softmax")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    stats=audit(args.device,args.normalization_mode)
    val=json.dumps(stats,indent=2)
    if args.output: args.output.write_text(val+"\n",encoding="utf8")
    print(val)


if __name__=="__main__":
    main()
