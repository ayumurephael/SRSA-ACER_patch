"""Six-rank shape admission using a real optimizer step; output envelopes are tied to SHA/UUID."""
import argparse, json, math, os, subprocess, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from shifted_attention.config import SlotACERConfig
from shifted_attention.model import SRSAACER
from shifted_attention.train import execution_config, scaled_loss
from shifted_attention.data import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--repeat",type=int,default=10)
    a=p.parse_args()
    if a.warmup<1 or a.repeat<1: raise ValueError("positive warmup and timing required")
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev=torch.device("cuda",rank)
    dist.init_process_group("nccl",device_id=dev)
    assert dist.get_world_size()==6 and "H100" in torch.cuda.get_device_name(dev)
    if a.policy.exists(): raise FileExistsError(a.policy)
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    prop=torch.cuda.get_device_properties(dev)
    uuid="GPU-"+str(prop.uuid).lower().removeprefix("gpu-")
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info(dev)
    cap=int(free//2**30)-2
    if cap<5: raise RuntimeError(f"rank {rank}: insufficient free capacity {free}")
    torch.cuda.set_per_process_memory_fraction(cap*2**30/total,dev)
    cfg=execution_config(SlotACERConfig.for_system("F",stream_width=256),"adaptive-lag-v1")
    torch.manual_seed(17)
    extra = 20 if cap >= 36 else 12 if cap >= 24 else 6 if cap >= 12 else 2
    model=SRSAACER(cfg,execution_profile="adaptive-lag-v1",activation_extra_gib=extra).to(dev)
    net=DDP(model,device_ids=[rank],broadcast_buffers=False)
    opt=torch.optim.AdamW(model.decay_parameter_groups(.05),lr=1e-5,betas=(.9,.95))
    rows=[]
    # Include boundaries of adaptive activation bins; largest case includes all long-distance bins.
    for t,n in [(512,16),(1024,32),(1024,128),(2048,64),(2048,16),(2048,1),(2048,32),(2048,128),(4096,1),(4096,32),(4096,128),(8192,1),(8192,32),(8192,128)]:
        x=torch.randn(1,t,n,device=dev)
        seen=torch.ones_like(x,dtype=torch.bool)
        tm=torch.arange(t,device=dev,dtype=torch.float64)[None,:]
        cv=torch.ones(1,n,device=dev,dtype=torch.bool)
        rv=torch.ones(1,t,device=dev,dtype=torch.bool)
        mask=torch.rand(1,n,t//8,device=dev)<.15
        mask[:,:,0]=False
        batch={"R":(torch.arange(n,device=dev)%13==0)[None,:],"Y":(tm>t*.5)}
        weights=torch.stack([x.new_tensor(1.),x.new_tensor(1./t),1./(mask.sum()*8).clamp_min(1)])
        durations=[]
        for it in range(a.warmup+a.repeat):
            if it==a.warmup:
                dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(dev)
            ts=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=net(x,seen,tm,cv,rv,reconstruction_mask=mask)
            loss,_=scaled_loss(out,batch,(cv,rv),weights)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize(dev)
            if it>=a.warmup: durations.append(time.perf_counter()-ts)
        row=dict(t=t,n=n,seconds=durations,allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20,grad_norm=float(norm))
        rows.append(row)
        if rank==0: print(json.dumps(row),flush=True)
    model.eval()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        ev=model(x.repeat(2,1,1),seen.repeat(2,1,1),tm.repeat(2,1),cv.repeat(2,1),rv.repeat(2,1))
        if not all(torch.isfinite(ev[k]).all() for k in ("root_logits","anomaly_logits")):
            raise RuntimeError("nonfinite full-width evaluation")
    torch.cuda.synchronize()
    eval_peak=dict(batch=2,t=t,n=n,allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20)
    allrows=[None]*6
    dist.all_gather_object(allrows,dict(rank=rank,uuid=uuid,free_mib=free/2**20,cap=cap,extra=extra,rows=rows,eval_peak=eval_peak))
    if rank==0:
        caps=[r["cap"] for r in allrows]
        cards=[]
        for r in allrows:
            peak=max(z["reserved_mib"] for z in r["rows"])
            if peak>r["cap"]*1024:raise RuntimeError("allocator cap exceeded")
            cards.append(dict(device_uuid=r["uuid"],minimum_free_mib=math.ceil(max(peak, r["eval_peak"]["reserved_mib"]))+1024,
                              evidence="ACER joint FP32-state/BF16 complete step on this UUID at "+sha,
                              limits={k:[[8192,128]] for k in ("joint","clean","masked")},
                              fallback_joint_limits=[[8192,128]]))
        atomic_json(a.policy,dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,sha=sha,cards=cards,
                    allocator_caps_gib=caps,activation_extra_gib=[r["extra"] for r in allrows],stress=allrows))
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__": main()
