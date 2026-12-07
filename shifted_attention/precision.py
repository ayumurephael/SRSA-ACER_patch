"""Paired precision acceptance checks on the frozen architecture (Implementation E, item 5)."""
import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import atomic_json
from .model import SRSA


from .mechanism import dense_relation, probe_batch


def error_statistics(parts, limit):
    x = np.concatenate(parts)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite errors on nonempty support")
    q = np.quantile(x,[.5,.95,.99])
    return dict(count=int(x.size),mean=float(x.mean()),rmse=float(np.sqrt(np.square(x).mean())),
                p50=float(q[0]),p95=float(q[1]),p99=float(q[2]),maximum=float(x.max()),
                target=limit,count_above_target=int((x>limit).sum()),maximum_within_target=bool(x.max()<=limit))


@torch.inference_mode()
def check_precision(model, device, *, seed=20261126, draws=8):
    if draws<=0:
        raise ValueError("positive sample count required")
    device = torch.device(device)
    if device.type=="cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("native CUDA bf16 is required")
    fp32 = copy.deepcopy(model).to(device=device,dtype=torch.float32).eval()
    fp64 = copy.deepcopy(fp32).double()
    cfg = fp32.config
    rng = np.random.default_rng(seed)
    errors = {kind:{k:[] for k in ("relation_output","root_logits","anomaly_logits",
                                     "root_probability","anomaly_probability")}
              for kind in ("fp32_vs_fp64","bf16_vs_fp32")}
    masks = {k:0 for k in errors}
    fixtures = []
    for n in range(draws):
        b,c,p = 2,(1 if n%4==3 else 3+n%3),6+n%3
        t = p*cfg.patch_width-1-n%3
        shape = (b,t,c)
        x = rng.normal(size=shape).astype("f4")
        row = np.ones((b,t),dtype=bool)
        row[1,-(cfg.patch_width+1):] = False
        channel = np.ones((b,c),dtype=bool)
        if c>1:
            channel[1,-1]=False
        observed = (rng.random(shape)>.17) & row[:,:,None] & channel[:,None,:]
        observed[:,cfg.patch_width:2*cfg.patch_width,0] = False
        observed[:,0,:] = False
        x[~observed] = 0
        clock = 1e9 + np.cumsum(rng.uniform(.5,1.5,(b,t)),axis=1)
        z = rng.normal(size=(b,c,p,cfg.stream_width)).astype("f4")
        z -= z.mean(-1,keepdims=True)
        z /= np.sqrt(z.var(-1,keepdims=True)+1e-5)
        active = np.pad(observed,((0,0),(0,p*cfg.patch_width-t),(0,0))).transpose(0,2,1).reshape(b,c,p,-1).any(-1)
        tensor = lambda array: torch.from_numpy(array).to(device)
        obs,clock_t,chan,row_t,token = map(tensor,(observed,clock,channel,row,active))
        block = n%cfg.blocks
        previous = rng.normal(size=z.shape).astype("f4")
        zz, cc = tensor(z), tensor(previous)
        reference = None
        if not cfg.shifted_control:
            reference = dense_relation(fp64.blocks[block].channel_attention,zz.double(),cc.double(),token,token).cpu().numpy()
        outputs = []
        for net,dt,amp in ((fp64,torch.float64,False),(fp32,torch.float32,False),(fp32,torch.float32,True)):
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                out = net(tensor(x).to(dt),obs,clock_t,chan,row_t)
                shift = net.blocks[block].channel_attention(zz.to(dt),cc.to(dt),token,token)
            item = {k:v.detach().double().cpu().numpy() for k,v in out.items()
                    if k in ("root_logits","anomaly_logits")}
            for task in ("root","anomaly"):
                item[task+"_valid"]=out[task+"_valid"].cpu().numpy()
                # Production scoring explicitly casts BF16 logits to FP32 before sigmoid.
                logits=out[task+"_logits"].to(torch.float64 if dt==torch.float64 else torch.float32)
                item[task+"_probability"]=torch.where(out[task+"_valid"],logits.sigmoid(),0.).double().cpu().numpy()
            item["relation_output"] = shift.double().cpu().numpy()
            outputs.append(item)
        if reference is not None and not np.allclose(outputs[0]["relation_output"],reference,atol=1e-10,rtol=1e-10):
            raise AssertionError("FP64 channel operator differs from independent dense reference")
        if reference is not None:
            outputs[0]["relation_output"] = reference
        for (kind,pool),left,right in zip(errors.items(),outputs,outputs[1:]):
            for task in ("root","anomaly"):
                masks[kind] += int((left[task+"_valid"]!=right[task+"_valid"]).sum())
            for key in pool:
                mask = active if key=="relation_output" else left[key.split("_")[0]+"_valid"]
                pool[key].append(np.abs(left[key][mask]-right[key][mask]).ravel())
        fixtures.append(dict(draw=n,shape=[b,t,c],patches=p,operator_layer=block,valid_tokens=int(active.sum()),
                             observed=int(observed.sum()),normalized_input_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    stats = {kind:{name:error_statistics(x,1e-5 if kind=="fp32_vs_fp64" else 2e-2)
                   for name,x in group.items()} for kind,group in errors.items()}
    fingerprint=hashlib.sha256()
    for name,value in sorted(fp32.state_dict().items()):
        fingerprint.update(name.encode("utf8")+b"\0"+value.contiguous().cpu().numpy().tobytes())
    return dict(device=str(device),hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                pytorch=torch.__version__,cuda_runtime=torch.version.cuda,parameter_count=sum(p.numel() for p in fp32.parameters()),
                fp32_state_sha256=fingerprint.hexdigest(),fp32_matmul_precision=torch.get_float32_matmul_precision(),
                seed=seed,draws=fixtures,error_unit="elementwise absolute difference on common valid support",
                sampling="paired NumPy PCG64 streams; standard normal public values, standardized operator features, "
                    "irregular clocks, partial last patch, random missing entries, a missing channel patch, "
                    "row and channel padding, empty point, singleton every fourth draw",
                references=dict(relation_output="independent dense FP64 SRSA" if not cfg.shifted_control else "FP64 shifted control",
                                logits="identical end-to-end production graph and parameters in FP64",
                                probability="sigmoid on valid coordinates after logit cast"),
                mask_mismatches=masks,errors=stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--seed",type=int,default=20261126)
    p.add_argument("--draws",type=int,default=8)
    p.add_argument("--mode",choices=["precision","routes","both"],default="precision")
    p.add_argument("--split",type=Path,help="Published corpus split used for route probes")
    p.add_argument("--indices",type=int,nargs="+",default=[0])
    p.add_argument("--layers",type=int,nargs="+",default=None,help="Zero-based layer indices for route probes")
    p.add_argument("--include-weights",action="store_true",help="Write full G matrices into the route report")
    args=p.parse_args()
    if args.mode != "precision" and args.split is None:
        p.error("--split is required for route probes")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.checkpoint:
        from .evaluation.inference import Predictor
        model=Predictor(args.checkpoint,"cpu").model
    else:
        model=SRSA()
    report = check_precision(model,args.device,seed=args.seed,draws=args.draws) if args.mode != "routes" else {}
    if args.mode != "precision":
        from .data import Corpus, build_index, collate
        build_index(args.split)
        ds = Corpus(args.split)
        if any(i<0 or i>=len(ds) for i in args.indices):
            raise ValueError("An index falls outside the corpus split")
        sample_ids = [bytes(ds.table[i]["id"]).decode("ascii") for i in args.indices]
        batch = {k:v.to(args.device) for k,v in collate([ds[i] for i in args.indices]).items() if k!="index"}
        report["mechanism"] = probe_batch(model.to(args.device).eval(),batch,args.layers,
                                           include_weights=args.include_weights)
        report["probe_source"] = {"split":str(args.split),"manifest_sha256":ds.meta["manifest_sha256"],
                                  "indices":args.indices,"window_ids":sample_ids,
                                  "precision":"fp32 (clean view)"}
    if args.checkpoint:
        report["checkpoint_sha256"]=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    report["weights"]="checkpoint" if args.checkpoint else "seeded initialization"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,report)
    print(args.output)


if __name__=="__main__":
    main()
