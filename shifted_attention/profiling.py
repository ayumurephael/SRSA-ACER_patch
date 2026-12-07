"""Measure forward/backward by real corpus width; account separately for dense forward MACs."""
import argparse
from dataclasses import asdict
from itertools import cycle, islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .config import ACERConfig, SlotACERConfig, config_from_checkpoint
from .data import Corpus, atomic_json, build_index, collate
from .model import SRSAACER


def forward_flops(cfg, batch, rows, channels, selected_patches=0):
    """Shape-based forward GEMM estimate. Multiply-add = 2; excludes nonlinearities/backward."""
    b, n, w, s, d = batch, channels, cfg.patch_width, cfg.stream_width, cfg.final_width
    p = (rows + w - 1) // w
    tokens = b * n * p
    if min(batch, rows, channels) < 1 or not 0 <= selected_patches <= tokens:
        raise ValueError("Invalid batch geometry or selected patch count")
    def corrected(a, out):
        return 4*a*out + 2*out*out
    def mha(q, k):
        return 4*(q+k)*d*d + 4*q*k*d

    tokenizer = tokens*corrected(3*w,s)
    time_and_ffn = 40*tokens*s*s + 4*b*n*p*p*s
    if cfg.shifted_control:
        relation = (12 if cfg.system == "B" else 10)*tokens*s*s + 4*b*p*n*n*s
    elif n == 1:
        relation = 0  # SRSA's exact no-donor shortcut
    else:
        k, h, dr = cfg.route_slots, cfg.relation_heads, cfg.route_dim
        relation = 12*tokens*s*s
        if k > 1:
            relation += 4*tokens*s*k*h*dr
        read_slots = 1 if cfg.merge_slots else k
        relation += 2*b*k*h*dr*n*n*p + 4*b*k*n*n*p*s + 4*b*read_slots*n*p*p*s
    stack = cfg.blocks*(time_and_ffn + relation)
    m, seeds = cfg.root_seeds, cfg.point_seeds
    if isinstance(cfg, ACERConfig):
        # Channel-seed PMA pools N tokens per patch, never N*T tokens.
        point = b*p*(mha(seeds,n)+16*seeds*d*d+corrected(seeds*d,d)+2*d*w)
        # Query, G1 and output project NP tokens; K and V project only P
        # shared evidence tokens; two attention products retain full context.
        root = 22*tokens*d*d + 4*b*p*d*d + 4*tokens*p*d + 2*tokens*d
        decoder = selected_patches*(4*d*d+2*d*w) if cfg.aux_reconstruction else 0
    else:
        # Comparability of the original SRSA cost ledger (historical immutable runs).
        root = b*n*(mha(m,p)+16*m*d*d+corrected(m*d,d)) + b*(mha(n,n)+2*n*d)
        point = 2*tokens*w*d*d + b*p*w*(mha(seeds,n)+16*seeds*d*d+corrected(seeds*d,d)+2*d)
        decoder = selected_patches*w*(6*d*d+2*d) if cfg.aux_reconstruction else 0
    aux_encoder = stack if cfg.aux_reconstruction else 0
    supervised = tokenizer + stack + root + point
    result = dict(tokenizer=tokenizer, encoder=stack, root_readout=root, point_readout=point,
                total=supervised, auxiliary_encoder=aux_encoder, auxiliary_decoder=decoder,
                auxiliary=aux_encoder+decoder, joint=supervised+aux_encoder+decoder)
    if isinstance(cfg,SlotACERConfig):
        # Fused production backend keeps all receiver channels in each local tile.
        # Report its two backward sweeps separately from forward FLOPs. Padding to
        # MMA hardware tile multiples, scalar reductions and memory traffic are excluded.
        contraction = 2*tokens*p*d
        result.update(slot_attention_forward=2*contraction,
                      slot_attention_production_backward=7*contraction,
                      slot_affinity_elements=b*cfg.readout_heads*n*p*p)
        # Forward-equivalent work beyond the usual two backward GEMMs per forward
        # GEMM: (7F - 2*2F)/3 = F. Used for placement, never charged to forward FLOPs.
        result["slot_replay_work"] = contraction
    return result


def profile(dataset,model,widths,repeats,warmup,device):
    from .train import masks,scaled_loss,reconstruction_coordinates,diagnostic_counts,task_weights
    if repeats<=0 or warmup<0:
        raise ValueError("Require positive measured windows and nonnegative warmup")
    rows=[]
    model.train()
    for n in widths:
        indices=np.flatnonzero(dataset.table["n"]==n)
        if not len(indices):
            raise ValueError(f"Corpus has no records with width {n}")
        real_rows=0
        flops=aux_encoder=aux_decoder=masked_patches=masked_points=0
        elapsed=0.
        distinct=set()
        for rep,idx in enumerate(islice(cycle(indices),warmup+repeats)):
            batch=collate([dataset[idx]])
            m=masks(batch)
            v=tuple(item.to(device) for item in m)
            selected = None
            if model.config.aux_reconstruction:
                stable_id = int(bytes(dataset.table[int(idx)]["id"]), 16)
                selected, count = reconstruction_coordinates(batch,model.config.patch_width,17,
                                                              [rep // len(indices)], [stable_id])
            batch={k:value.to(device) for k,value in batch.items() if k!="index"}
            model.zero_grad(set_to_none=True)
            if device.type=="cuda":
                torch.cuda.synchronize(device)
                if rep==warmup:
                    torch.cuda.reset_peak_memory_stats(device)
            start=perf_counter()
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                result=model(*(batch[k] for k in ("values","observed","time","channel_valid","row_valid")),
                             reconstruction_mask=None if selected is None else selected.to(device))
            counts = list(diagnostic_counts(v).unbind())
            if selected is not None:
                counts.append(count.to(device))
            weight=task_weights(torch.stack(counts),1)
            loss,_=scaled_loss(result,batch,v,weight)
            loss.backward()
            if device.type=="cuda":
                torch.cuda.synchronize(device)
            if rep>=warmup:
                elapsed+=perf_counter()-start
                t=int(batch["row_valid"].sum())
                real_rows+=t
                distinct.add(int(idx))
                amount = int(selected.sum()) if selected is not None else 0
                estimate = forward_flops(model.config,1,batch["values"].size(1),n,amount)
                flops += estimate["total"]
                aux_encoder += estimate["auxiliary_encoder"]
                aux_decoder += estimate["auxiliary_decoder"]
                masked_patches += amount
                masked_points += int(count) if selected is not None else 0
        rows.append(dict(width=n,measured_windows=repeats,warmup_windows=warmup,distinct_measured_windows=len(distinct),
                         real_rows=real_rows,seconds=elapsed,real_rows_per_second=real_rows/elapsed,
                         supervised_forward_gemm_flops=flops, auxiliary_encoder_gemm_flops=aux_encoder,
                         auxiliary_decoder_gemm_flops=aux_decoder,
                         joint_forward_gemm_flops=flops+aux_encoder+aux_decoder,
                         masked_patches=masked_patches,masked_scalars=masked_points,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else 0))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",type=Path,required=True,help="Path to a published corpus split directory")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--widths",nargs="+",type=int,default=[1,4,8,16,32,64,128])
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--windows",type=int,default=200)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--system", choices=("F","B","A","H192","H512","Kmerge"), default="F")
    p.add_argument("--stream-width", type=int, help="Profile an untrained preset at this stream width.")
    args=p.parse_args()
    device=torch.device(args.device)
    if args.checkpoint is not None and args.stream_width is not None:
        p.error("--checkpoint sets the architecture; omit --stream-width")
    cfg=SlotACERConfig.for_system(args.system, stream_width=args.stream_width)
    saved=None
    if args.checkpoint is not None:
        saved=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        cfg=config_from_checkpoint(saved["model_config"])
        if not isinstance(cfg,ACERConfig):
            raise ValueError("ACER profiling requires an ACER checkpoint")
    torch.manual_seed(17)
    model=SRSAACER(cfg).to(device)
    if saved is not None:
        model.load_state_dict(saved["model"])
        del saved
    build_index(args.split)
    ds=Corpus(args.split)
    results=profile(ds,model,args.widths,args.windows,args.warmup,device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,dict(config=asdict(cfg),manifest_sha256=ds.meta["manifest_sha256"],
                timing="one window, model forward + joint configured pretraining objectives + backward; I/O and optimizer excluded",
                flops="Both views. One multiply-add counts two; includes padded matrix shapes. Excludes elementwise operations, reductions other than matrix products, backward, rematerialization and optimizer.",
                torch=str(torch.__version__),device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                widths=results))

if __name__=="__main__":
    main()
