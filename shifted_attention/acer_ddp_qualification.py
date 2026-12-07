"""Six-rank NCCL acceptance: paired whole-update gradients and AdamW replay.

Run on ONE node: torchrun --standalone --nproc-per-node=6 -m
shifted_attention.acer_ddp_qualification --output /path/to/ddp-admission.json
Uses fabricated public tensors only; no dataset credentials or train checkpoints.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import io
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import SlotACERConfig
from .model import SRSAACER
from .train import diagnostic_counts, masks, reconstruction_coordinates, scaled_loss, task_weights
from .data import atomic_json


def make_batch(i,step):
    # Vary masks and shapes by canonical window; one rank has no labels for RCA.
    g=torch.Generator().manual_seed(4009+100*step+i)
    b,t,n=1,17+(i%5)*4,1+(i%4)
    shape=(b,t,n)
    observed=torch.rand(shape,generator=g)>.16
    x=torch.randn(shape,generator=g).masked_fill(~observed,0.)
    b=dict(values=x,observed=observed,time=torch.arange(t,dtype=torch.float64)[None],
           channel_valid=torch.ones((1,n),dtype=torch.bool),row_valid=torch.ones((1,t),dtype=torch.bool),
           E=torch.ones((1,n),dtype=torch.bool),R_known=torch.full((1,n),i%6!=0),
           R=torch.rand((1,n),generator=g)>.6,Y_known=torch.rand((1,t),generator=g)>.3,
           Y=torch.rand((1,t),generator=g)>.65)
    selected,count=reconstruction_coordinates(b,8,17,[step],[i])
    return b,selected,count


def perform(model,indices,step,device,world,dist_mode,split):
    items=[make_batch(i,step) for i in indices]
    nums=sum((torch.cat((diagnostic_counts(masks(b)),k.reshape(1))) for b,_,k in items),
             torch.zeros(3,dtype=torch.int64)).to(device)
    if dist_mode: dist.all_reduce(nums)
    if dist_mode:
        scale=task_weights(nums,world)
    else:
        # DDP multiplies each local loss by the world size *before* the
        # BF16 VJP, then averages FP32 parameter grads. Match both rounding
        # locations. Applying 1/world before the BF16 VJP is mathematically
        # equivalent but would compare two different finite-precision programs.
        scale=torch.tensor([world/n if n else 0. for n in nums.tolist()],device=device)
    # Mixed final task must reduce all previously unsynchronized branches.
    work=[(b,m,v) for ix,(b,m,_) in enumerate(items) for v in
          (("clean","masked") if split and ix==len(items)-1 else ("joint",))]
    for ii,(b,m,kind) in enumerate(work):
        b={k:v.to(device) for k,v in b.items()}; valid=masks(b)
        from contextlib import nullcontext
        sync=model.no_sync() if dist_mode and ii+1<len(work) else nullcontext()
        with sync:
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                out=model(*(b[k] for k in ("values","observed","time","channel_valid","row_valid")),
                          reconstruction_mask=m.to(device) if kind!="clean" else None,
                          reconstruction_only=kind=="masked")
            if kind=="masked":loss=out["reconstruction_sse"]*scale[2]
            else:loss,_=scaled_loss(out,b,valid,scale[:2] if kind=="clean" else scale)
            if kind=="masked" and dist_mode and ii+1==len(work):
                loss+=sum(p.flatten()[0]*0. for p in model.parameters())
            loss.backward()
    return nums.tolist()


def compare(a,b,which):
    byname={}
    for k,x in a.items():
        y=b[k]
        delta=(x-y).double(); ref=y.double().norm().item()
        rel=delta.norm().item()/max(ref,1.e-8)
        ae=delta.abs().max().item()
        if not torch.isfinite(delta).all() or (rel>.02 and ae>1.e-5):
            raise AssertionError((which,k,rel,ae,ref))
        byname[k]=[rel,ae,ref]
    return dict(max_abs=max(x[1] for x in byname.values()), tensors=len(byname),
                max_rel_above_floor=max((x[0] for x in byname.values() if x[2]>1.e-6),default=0),
                by_tensor_rel_abs_reference_norm=byname)


def main():
    import os
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    local=int(os.environ["LOCAL_RANK"]);device=torch.device("cuda",local)
    torch.cuda.set_device(device);dist.init_process_group("nccl")
    rank=dist.get_rank(); world=dist.get_world_size()
    if world!=6:raise RuntimeError("six ranks required")
    cfg=replace(SlotACERConfig.fixture(),stream_width=64,route_dim=32)
    torch.manual_seed(101);net=DDP(SRSAACER(cfg).to(device),device_ids=[local],broadcast_buffers=False)
    reference=deepcopy(net.module) if rank==0 else None
    ids=list(range(rank,24,6)); opt=torch.optim.AdamW(net.module.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95))
    counts=perform(net,ids,1,device,world,True,True)
    report={"architecture_id":cfg.architecture_id,"normalization_mode":cfg.normalization_mode,"world":world,"global_batch":24,"width":64,"blocks":1,"backend":"nccl",
            "precision":"bf16-matmul-fp32-state","task_counts":counts}
    if rank==0:
        reference_counts=perform(reference,range(24),1,device,world,False,False)
        for parameter in reference.parameters():
            if parameter.grad is not None:parameter.grad.div_(world)
        assert counts==reference_counts
        grads=lambda mdl:{k:p.grad for k,p in mdl.named_parameters() if p.requires_grad}
        report["single_vs_ddp_grad"]=compare(grads(net.module),grads(reference),"whole gradient")
        report["gradient_reference"]="serial 24 joint windows; independent scalar global counts weights, identical BF16 loss scaling, FP32 division by six"
        del reference
    dist.barrier();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    snap=io.BytesIO()
    torch.save({"model":net.module.state_dict(),"opt":opt.state_dict()},snap)
    def second_step():
        opt.zero_grad(set_to_none=True);perform(net,ids,2,device,world,True,True)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    second_step()
    expected={k:v.detach().clone() for k,v in net.module.state_dict().items()}
    snap.seek(0); restore=torch.load(snap,weights_only=False)
    net.module.load_state_dict(restore["model"]);opt.load_state_dict(restore["opt"]);second_step()
    replay=compare(net.module.state_dict(),expected,"resumed update")
    rs=[None]*world;dist.all_gather_object(rs,replay["max_abs"])
    if rank==0:
        report["per_rank_replay_max_abs"]=rs;report["passed"]=True
        args.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(args.output,report)
        print("SRSA-ACER six-rank NCCL gradients/replay passed:",args.output,flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
