"""Train the joint detector/localizer with a globally normalized diagnostic and masked-reconstruction losses."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import ACERConfig, SlotACERConfig, config_from_checkpoint
from .data import REPLACEMENT_EDITION
from .rank_balance import RANK_BALANCE_VERSION, SHAPE_BALANCE_VERSION, rank_offsets
from .data import Corpus, atomic_json, build_index, collate, consumption_order, production_edition, selection_subset, validation_halves, MODES
from .model import SRSAACER as ShiftedAttentionModel
from .throughput import ThroughputMeasurement, fresh_output
from .replacement_sampling import SAMPLER_VERSION, epoch_budget, is_replacement
from . import view_training as views
from .view_schedule import make_plan, policy_digest
from .resources import ResourceMeter,parameter_ledger


def masks(batch):
    seen = batch["observed"] & batch["channel_valid"][:,None,:] & batch["row_valid"][:,:,None]
    return (batch["channel_valid"] & batch["R_known"] & batch["E"] & seen.any(1),
            batch["row_valid"] & batch["Y_known"] & seen.any(2))


MASK_VERSION = "srsa-mask-v1"
NORMALIZATION_VERSION = "sster-prefix64-median-iqr-clip30-v1"
LOSS_VERSION = "acer-window-zlpr-point-bce-masked-scalar-mse-v1"
DECODER_VERSION = "direct-patch-mlp-v1"


def diagnostic_counts(valid):
    """RCA averages over windows, TSAD over observed and labelled time points."""
    root, point = valid
    return torch.stack((root.any(dim=-1).sum(), point.sum()))


def root_zlpr_sum(logits, labels, valid):
    """Sum independent per-window positive/negative violations (including healthy windows).

    A finite sentinel logit 0 contributes to both LSEs; even a completely empty
    row has a finite value, zero derivative, and is not counted in the mean.
    Unknown labels/logits never enter the reductions.
    """
    z = logits.float()
    zero = z.new_zeros(z.shape[0], 1)
    def term(scores, keep):
        return torch.logsumexp(torch.cat((zero, scores.masked_fill(~keep, -torch.inf)), dim=-1), dim=-1)
    return (term(-z, valid & (labels == 1)) + term(z, valid & (labels == 0))).sum()


def scaled_loss(output, batch, valid, weights):
    # Static-shape masks avoid CUDA nonzero() host synchronization on every
    # microstep. Clear both unknown labels AND logits before BCE arithmetic.
    point = torch.where(valid[1], output["anomaly_logits"].float(), 0.)
    target = torch.where(valid[1], batch["Y"].float(), 0.)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(point, target, reduction="none")
    sums = [root_zlpr_sum(output["root_logits"], batch["R"], valid[0]),
            torch.where(valid[1], bce, 0.).sum()]
    if "reconstruction_sse" in output:
        sums.append(output["reconstruction_sse"].float().reshape(()))
    numerators = torch.stack(sums)
    if numerators.shape != weights.shape:
        raise ValueError("model losses and training task weights disagree")
    return (numerators * weights).sum(), numerators.detach()


def reconstruction_coordinates(batch, w, seed, pass_ids, window_ids, *, report=False):
    """CPU RNG keyed by stable ID and canonical channel. Draw only on eligible patches."""
    obs = batch["observed"] & batch["channel_valid"][:,None,:] & batch["row_valid"][:,:,None]
    if obs.device.type != "cpu":
        raise ValueError("mask draws must use the pinned CPU RNG convention")
    padded = torch.nn.functional.pad(obs.transpose(1,2), (0,(-obs.shape[1])%w))
    cells = padded.unflatten(-1, (-1,w))
    eligible = cells.any(dim=-1)
    selected = torch.zeros_like(eligible)
    if len(pass_ids) != len(selected) or len(window_ids) != len(selected):
        raise ValueError("supply a pass number and window ID for each sample")
    proposed = restored = 0
    original_ids = batch.get("canonical_channel_id")
    for b, (pass_id, window_id) in enumerate(zip(pass_ids, window_ids)):
        for i in batch["channel_valid"][b].nonzero().flatten().tolist():
            patches = eligible[b,i].nonzero().flatten()
            n = patches.numel()
            if not n:
                continue
            channel = i if original_ids is None else int(original_ids[b,i])
            key = f"{MASK_VERSION}|{seed}|{pass_id}|{window_id}|{channel}".encode("utf8")
            seed64 = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            generator = torch.Generator(device="cpu").manual_seed(seed64)
            draws = torch.rand(n, dtype=torch.float32, generator=generator) < 0.15
            count = int(draws.sum())
            proposed += count
            if count == n:
                draws[int(torch.randint(n,(1,),generator=generator))] = False
                restored += 1
            selected[b,i,patches] = draws
    count = (cells & selected.unsqueeze(-1)).sum(dtype=torch.int64)
    if report:
        # Global sums of these counters describe realized patch and scalar mask rates.
        return selected, count, torch.tensor([proposed, restored, int(eligible.sum()), int(obs.sum())], dtype=torch.int64)
    return selected, count


def task_weights(counts, world):
    """DDP averages per-rank gradients; every task has its own whole-update denominator."""
    return (world / counts.float().clamp_min(1)) * (counts > 0)


def learning_rate(step,total,warmup,peak=3e-4,end=3e-5):
    if step<=warmup:
        return peak*step/warmup
    return end+(peak-end)*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))


def rank_info():
    return (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def reduce_sum(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def atomic_save(payload,path):
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    torch.save(payload,temp)
    os.replace(temp,path)


def publish_checkpoint(snapshot, path):
    """Atomically publish an alias on filesystems with or without hard links."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(snapshot, tmp)
        except OSError:
            shutil.copyfile(snapshot, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def versions():
    import platform
    import subprocess
    files=sorted(Path(__file__).parent.glob("*.py"))
    digest=hashlib.sha256()
    for f in files:
        digest.update(f.name.encode())
        digest.update(f.read_bytes())
    try:
        revision=subprocess.run(["git","-C",str(Path(__file__).resolve().parent.parent),"rev-parse","HEAD"],
                                check=True,capture_output=True,text=True).stdout.strip()
    except (OSError,subprocess.CalledProcessError):
        revision=None
    return dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                cuda=torch.version.cuda,source_sha256=digest.hexdigest(),git_commit=revision)


def save_checkpoint(path,model,opt,state,config,device):
    rank,world=rank_info()
    rng = dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)
    all_rng=[None]*world
    if world>1:
        dist.all_gather_object(all_rng,rng)
    else:
        all_rng[0]=rng
    if rank==0:
        atomic_save(dict(model_config=asdict(config),model=model.state_dict(),optimizer=opt.state_dict(),
                         rng=all_rng,versions=versions(),**state),path)
    barrier()


class RankIndices:
    def __init__(self, records, seed, budget, cursor, rank, world, effective, *, balance=False,
                 config=None, microbatch=1, view_policy=None):
        self.records,self.seed,self.budget = records,seed,budget
        self.cursor,self.rank,self.world,self.effective = cursor,rank,world,effective
        self.view_policy = view_policy
        self.balance = balance
        self.config, self.microbatch = config, microbatch

    def blocks(self):
        pos=self.cursor
        size=len(self.records)
        epoch=-1
        batch_size = self.effective * self.world
        while True:
            # A single update may include the tail of one corpus pass and the head of the next.
            block = np.empty(batch_size, dtype=np.int64)
            filled = 0
            while filled < batch_size:
                generation, idx = divmod(pos+filled, size)
                if generation!=epoch:
                    seats=epoch_budget(self.records,self.budget,generation)
                    order=consumption_order(self.records,self.seed,seats,generation)
                    epoch=generation
                take = min(size-idx, batch_size-filled)
                block[filled:filled+take] = order[idx:idx+take]
                filled += take
            yield pos, block
            pos += batch_size

    def __iter__(self):
        for pos, block in self.blocks():
            if self.view_policy:
                phase, plan = make_plan(self.records, block, self.config, self.view_policy["cards"])
                for slot, kind in plan[self.rank]:
                    yield pos+slot, int(block[slot]), kind, phase
            elif self.balance:
                offsets = rank_offsets(self.records, block, self.world, self.effective,
                                       config=self.config, microbatch=self.microbatch)[self.rank]
                for offset in offsets:
                    yield pos+int(offset), int(block[offset])
            else:
                begin = self.rank*self.effective
                yield from map(int,block[begin:begin+self.effective])


def canonical_visits(physical, first_ordinal):
    """Restore canonical IDs and retain the observed physical slot of every window."""
    ordinal, indices = physical[...,0], physical[...,1]
    turns, slots = ordinal.shape
    inverse = np.argsort(ordinal, axis=1)
    expected = np.arange(first_ordinal,first_ordinal+turns*slots).reshape(turns,slots)
    if not np.array_equal(np.take_along_axis(ordinal,inverse,axis=1),expected):
        raise ValueError("observed sample ordinals are missing, repeated, or assigned to the wrong update")
    canonical = np.take_along_axis(indices,inverse,axis=1).reshape(-1)
    return canonical.astype(np.uint32), inverse.reshape(-1).astype(np.uint32)


def gather_consumed(local_visits, effective, first_ordinal):
    """Gather the actual (ordinal, reader index) pairs from each rank after data loading."""
    rank, world = rank_info()
    local = np.asarray(local_visits,dtype=np.int64).reshape(-1,effective,2)
    parts = [local]
    if world > 1:
        parts = [None]*world
        dist.all_gather_object(parts,local)
    if rank == 0:
        physical = np.stack(parts,axis=1).reshape(-1,effective*world,2)
        return canonical_visits(physical, first_ordinal)
    return None, None


def id_sequence_digest(table, indices):
    digest=hashlib.sha256()
    for start in range(0,len(indices),16384):
        ids=table["id"][indices[start:start+16384]].tolist()
        digest.update(b"\n".join(ids)+b"\n")
    return digest.hexdigest()


def prior_indices(table, seed, budget, cursor):
    """Reconstruct the prefix only for older checkpoints without an observed ledger."""
    result=np.empty(cursor,dtype=np.uint32)
    offset=0
    for epoch,start in enumerate(range(0,cursor,len(table))):
        take=min(len(table),cursor-start)
        result[offset:offset+take]=consumption_order(table,seed,epoch_budget(table,budget,epoch),epoch)[:take]
        offset+=take
    return result


def check_checkpoint_contract(saved, contract):
    old = saved["contract"]
    model = old.get("model_config", {})
    if model.get("architecture_id") == ACERConfig.expected_architecture and "normalization_mode" not in model:
        old = {**old, "model_config": {**model, "normalization_mode": ACERConfig.expected_mode}}
    if old!=contract:
        raise ValueError("checkpoint resume contract differs from saved data, schedule, world or architecture")


def execution_config(config, profile):
    """Select implementation tile sizes while keeping the saved training contract intact."""
    if profile == "recipe":
        return config
    if profile not in ("wide-tiles-v1", "adaptive-remat-v1", "adaptive-lag-v1") or config.system != "F":
        raise ValueError("wide and adaptive execution profiles support the full SRSA system F only")
    return replace(config, channel_chunk_size=64, source_chunk_size=512,
                   time_chunk_size=256, patch_chunk_size=64)


def run(args):
    from .validation import validate

    world=int(os.environ.get("WORLD_SIZE","1"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    device=torch.device(args.device if args.device!="cuda" else f"cuda:{local}")
    if device.type=="cuda":
        torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo",timeout=timedelta(hours=18))
    rank,world=rank_info()
    config = training_config(args)
    plan = training_plan(args, world, config)
    probe_updates=getattr(args,"throughput_updates",0)
    probe_checkpoint=getattr(args,"throughput_from_checkpoint",None)
    if probe_updates<0 or (probe_checkpoint is not None and not probe_updates):
        raise ValueError("an explicit probe checkpoint requires a positive --throughput-updates")
    if probe_updates and args.resume:
        raise ValueError("use --throughput-from-checkpoint and a fresh probe output")
    if probe_checkpoint is not None and not probe_checkpoint.is_file():
        raise FileNotFoundError(probe_checkpoint)
    effective = args.global_batch // world
    edition = None if args.fixture else production_edition(args.dataset)
    balance_config = config if edition == REPLACEMENT_EDITION else None
    view_path = getattr(args, "view_policy", None)
    policy = views.read_policy(view_path) if view_path else None
    if policy:
        if not args.fixture and policy.get("architecture_id") != config.architecture_id:
            raise ValueError("Require an SRSA-ACER-specific GPU qualification; old SRSA view-policy limits are invalid")
        if not args.fixture and isinstance(config, SlotACERConfig) and policy.get("normalization_mode") != config.normalization_mode:
            raise ValueError("View policy must qualify this ACER normalization mode")
        plan["view_policy"] = policy
        plan["microtasks_per_rank"] = {"joint":4, "mixed":5}
        if edition != REPLACEMENT_EDITION and not args.fixture:
            raise ValueError("view scheduling requires the replacement release")
        if plan["activation_extra_gib_by_rank"] != policy["activation_extra_gib"]:
            raise ValueError("activation budgets differ from the qualified view policy")
        views.admit(policy,rank,device)
    meter=ResourceMeter(device,perf_counter())
    if rank==0:
        print(json.dumps({"plan": plan}), flush=True)
    if probe_updates:
        fresh_output(args.output,rank)
    else:
        args.output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        for split in ("train","validation","test"):
            build_index(args.dataset/split)
    barrier()
    train=Corpus(args.dataset/"train")
    val=Corpus(args.dataset/"validation")
    test=Corpus(args.dataset/"test")
    select,cal=validation_halves(val.table,tiny=args.fixture)
    subset = None
    if args.selection_windows is not None:
        select, subset = selection_subset(val.table,select,args.selection_windows)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    runtime_config = execution_config(config, getattr(args, "execution_profile", "recipe"))
    model=ShiftedAttentionModel(runtime_config,activation_extra_gib=plan["activation_extra_gib_by_rank"][rank],
                                execution_profile=plan["execution_profile"]).to(device)
    opt=torch.optim.AdamW(model.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95),eps=1e-8)
    net=DistributedDataParallel(model,device_ids=[local] if device.type=="cuda" else None,
                                broadcast_buffers=False) if world>1 else model
    contract=dict(dataset=[d.meta["manifest_sha256"] for d in (train,val,test)],seed=args.seed,
                  steps=args.steps,global_batch=args.global_batch,warmup=args.warmup,interval=args.interval,
                  world=world,microbatch=args.microbatch,model_config=asdict(config),
                  normalization_version=NORMALIZATION_VERSION,mask_version=MASK_VERSION,loss_version=LOSS_VERSION,
                  loss_weights=[1.0,1.0,float(config.aux_reconstruction)],
                  decoder_version=DECODER_VERSION, loss_denominators=["root_windows","observed_labelled_points","masked_observed_scalars"])
    if edition:
        contract["training_edition"]=edition
    if is_replacement(train.table):
        contract["sampler_version"]=SAMPLER_VERSION
    if args.balance_ranks:
        contract["rank_assignment"]=SHAPE_BALANCE_VERSION if balance_config else RANK_BALANCE_VERSION
    native_contract = dict(contract)
    if policy:
        contract["rank_assignment"] = "guarded-views:" + policy_digest(policy["cards"])
    if subset is not None:
        native_contract["selection_subset"] = {k:subset[k] for k in ("version","source_windows","selected_windows","id_sha256")}
        contract["selection_subset"]={k:subset[k] for k in ("version","source_windows","selected_windows","id_sha256")}
    latest=probe_checkpoint if probe_checkpoint is not None else args.output/"latest.pt"
    best=args.output/"best.pt"
    cursor=step=empty=0
    best_score=None
    consumed=np.empty(0,dtype=np.uint32)
    physical_slots=np.empty(0,dtype=np.uint32)
    reconstructed_prefix=0
    counts=np.zeros((129,7,4,3),dtype=np.int64)
    saved_view = None
    if args.resume and not latest.is_file():
        raise FileNotFoundError(f"missing checkpoint for --resume: {latest}")
    if latest.exists():
        if not args.resume and probe_checkpoint is None:
            raise FileExistsError(f"{latest} exists; pass --resume")
        saved=torch.load(latest,map_location="cpu",weights_only=False)
        expected_contract = native_contract if policy and "view_receipt" not in saved else contract
        check_checkpoint_contract(saved,expected_contract)
        if config_from_checkpoint(saved["model_config"]) != config:
            raise ValueError("checkpoint model metadata differs from training configuration")
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        step,cursor,empty,best_score=(saved[k] for k in ("step","cursor","empty","best_score"))
        counts[:]=saved["exposure"]
        if "resources" in saved:
            meter.state.update(saved["resources"])
        else:
            meter.state["unmeasured_prefix_windows"]=cursor
        if rank==0:
            if policy:
                saved_view = {k:saved[k] for k in ("view_receipt","physical_slots","consumed_indices") if k in saved}
            elif args.balance_ranks:
                physical_slots=saved["physical_slots"]
                if len(physical_slots)!=cursor:
                    raise ValueError("saved rank assignment ledger does not match sampler cursor")
            if "consumed_indices" in saved:
                consumed=saved["consumed_indices"]
                reconstructed_prefix=saved.get("reconstructed_prefix",0)
            else:
                consumed=prior_indices(train.table,args.seed,args.steps*args.global_batch,cursor)
                reconstructed_prefix=cursor
            if len(consumed)!=cursor:
                raise ValueError("saved consumption ledger does not match sampler cursor")
        r=saved["rng"][rank]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        if r["cuda"] is not None:
            torch.cuda.set_rng_state(r["cuda"],device)
        del saved
    if rank==0:
        if subset is not None:
            atomic_json(args.output/"selection-subset.json",subset)
        atomic_json(args.output/"parameter-ledger.json",parameter_ledger(model))
        atomic_json(args.output/"run.json",dict(contract=contract,plan=plan,versions=versions(),model_parameters=sum(
            p.numel() for p in model.parameters()),selection_windows=len(select),calibration_windows=len(cal)))
    sampler=RankIndices(train.table,args.seed,args.steps*args.global_batch,cursor,rank,world,effective,
                        balance=args.balance_ranks, config=config if policy else balance_config, microbatch=args.microbatch,
                        view_policy=policy)
    ledger = views.ViewLedger(sampler.blocks(),train.table,config,policy) if policy else None
    if saved_view is not None:
        expected = prior_indices(train.table,args.seed,args.steps*args.global_batch,cursor)
        ledger.restore(saved_view,expected)
        del saved_view
    loader=DataLoader(views.ViewWindows(train) if policy else train,batch_size=args.microbatch,sampler=sampler,
                      collate_fn=views.collate_view if policy else collate,
                      pin_memory=device.type=="cuda",num_workers=args.workers,
                      multiprocessing_context="spawn" if args.workers else None,
                      persistent_workers=args.workers>0,generator=torch.Generator().manual_seed(args.seed+rank))
    iterator=iter(loader)
    local_exposure=np.zeros_like(counts)
    local_consumed=[]
    session_start_step = step
    measurement=ThroughputMeasurement(args,device,rank,world,step) if probe_updates else None
    meter.train()
    while step<args.steps:
        step_started = perf_counter()
        phase,kinds,microbatches=views.read_update(iterator,effective//args.microbatch,policy is not None)
        if policy:
            model.activation_extra_gib = 0 if phase=="joint" else plan["activation_extra_gib_by_rank"][rank]
        for micro_idx,batch in enumerate(microbatches):
            if not args.balance_ranks:
                first = cursor+rank*effective+micro_idx*args.microbatch
                batch["ordinal"]=torch.arange(first,first+len(batch["index"]))
        clean_batches=[b for kind,b in zip(kinds,microbatches) if kind!="masked"]
        meter.count(clean_batches)
        valid_cpu=[masks(batch) for batch in microbatches]
        numbers=sum((diagnostic_counts(m) for kind,m in zip(kinds,valid_cpu)
                     if kind!="masked"),torch.zeros(2,dtype=torch.int64)).to(device)
        aux_masks=[None]*len(microbatches)
        if config.aux_reconstruction:
            chosen=[]
            for batch in microbatches:
                passes=(batch["ordinal"]//len(train)).tolist()
                ids=[int(bytes(train.table[int(j)]["id"]),16) for j in batch["index"].tolist()]
                chosen.append(reconstruction_coordinates(batch,config.patch_width,args.seed,passes,ids,report=True))
            aux_masks=[draw[0].to(device,non_blocking=True) if kind!="clean" else None for draw,kind in zip(chosen,kinds)]
            masked_draws=[draw for draw,kind in zip(chosen,kinds) if kind!="clean"]
            masked_count=sum((draw[1] for draw in masked_draws),torch.zeros((),dtype=torch.int64))
            numbers=torch.cat((numbers,masked_count.reshape(1).to(device)))
            mask_stats=sum((draw[2] for draw in masked_draws),torch.zeros(4,dtype=torch.int64)).to(device)
            if ledger:
                ledger.observe(phase,microbatches,kinds,chosen)
        reduce_sum(numbers)
        cursor+=args.global_batch
        for batch in clean_batches:
            if not ledger:
                local_consumed.extend(zip(batch["ordinal"].tolist(),batch["index"].tolist()))
            for i,idx in enumerate(batch["index"].tolist()):
                row=train.table[idx]
                known=(batch["R"][i]&batch["R_known"][i]&batch["E"][i]&batch["channel_valid"][i]).sum().item()
                local_exposure[int(row["n"]),int(row["k"]),int(row["mode"])]+= (1,int(row["k"]),known)
        if not numbers.any():
            empty+=1
            if cursor>=len(train) and step==0:
                raise ValueError("an entire corpus pass contains no supervised coordinates")
            continue
        weights=task_weights(numbers,world)
        meter.count_forwards(microbatches,config,
                             [int(item[0].sum()) for item in chosen] if config.aux_reconstruction else None,kinds=kinds)
        rate=learning_rate(step+1,args.steps,args.warmup)
        for group in opt.param_groups:
            group["lr"]=rate
        opt.zero_grad(set_to_none=True)
        logsum=torch.zeros_like(weights)
        for i,(cpu,m_cpu) in enumerate(zip(microbatches,valid_cpu)):
            stamp = measurement.view_start(kinds[i], cpu["values"].shape) if measurement else None
            batch={k:v.to(device,non_blocking=True) for k,v in cpu.items() if k not in ("index","ordinal")}
            valid=tuple(m.to(device,non_blocking=True) for m in m_cpu)
            sync=net.no_sync() if world>1 and i+1<len(microbatches) else nullcontext()
            with sync:
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                    kw = {"reconstruction_only":True} if kinds[i]=="masked" else {}
                    result=net(*(batch[k] for k in ("values","observed","time","channel_valid","row_valid")),
                               reconstruction_mask=aux_masks[i], **kw)
                if kinds[i]=="masked":
                    sse=result["reconstruction_sse"].float().reshape(())
                    loss=sse*weights[2]
                    subtotal=torch.stack((sse.new_zeros(()),sse.new_zeros(()),sse.detach()))
                elif kinds[i]=="clean":
                    loss,clean_sums=scaled_loss(result,batch,valid,weights[:2])
                    subtotal=torch.cat((clean_sums,clean_sums.new_zeros(1)))
                else:
                    loss,subtotal=scaled_loss(result,batch,valid,weights)
                if stamp is not None:
                    stamp[1].record()
                if ledger and phase!="joint" and i+1==len(microbatches):
                    # The final task may use only one head. Fire all reducer hooks
                    # so accumulated gradients from earlier no_sync views are reduced.
                    loss=loss+sum(p.reshape(-1)[0]*0. for p in model.parameters() if p.requires_grad)
                loss.backward()
                if stamp is not None:
                    stamp[2].record()
            logsum+=subtotal
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        if step-session_start_step<=5 or step%50==0:
            sums_logged=reduce_sum(logsum)
            loss_logged=sums_logged/numbers.clamp_min(1)
            rates=None
            if config.aux_reconstruction:
                proposed,restored,eligible,observed=reduce_sum(mask_stats).tolist()
                rates=dict(proposed_patches=proposed,restored_patches=restored,eligible_patches=eligible,
                           selected_patch_fraction=(proposed-restored)/max(1,eligible),
                           selected_point_fraction=numbers[2].item()/max(1,observed))
            if rank==0:
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                now = perf_counter()
                print(json.dumps(dict(step=step,cursor=cursor,view_phase=phase,lr=rate,
                                      rca_zlpr=float(loss_logged[0]),tsad_bce=float(loss_logged[1]),
                                      recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                                      step_seconds=now-step_started,
                                      cumulative_training_seconds=meter.state["training_seconds"]+now-meter.train_start,
                                      reconstruction_mse=float(loss_logged[2]) if config.aux_reconstruction else None,
                                      mask_statistics=rates,
                                      task_order=["rca_zlpr","tsad_bce"]+(["reconstruction_mse"] if config.aux_reconstruction else []),
                                      sums=sums_logged.tolist(),counts=numbers.tolist(),grad_norm=float(norm))),flush=True)
        if measurement is not None:
            if measurement.finished(step,cursor):
                barrier()
                if dist.is_initialized():
                    dist.destroy_process_group()
                return
            continue
        select_due = step%args.interval==0 or step==args.steps
        if select_due or (args.recovery_interval and step%args.recovery_interval==0):
            meter.pause_train()
            summary, wins = None, False
            if select_due:
                with views.evaluation_memory(policy,rank,device):
                    summary=validate(model,val,select,args.output/f"selection-{step:06d}.json",device,
                                     args.eval_batch,args.workers,purpose="selection")
                score=summary["selection_score"]
                if score is None and not args.fixture:
                    raise ValueError("undefined checkpoint-selection statistic")
                wins=best_score is None or (score is not None and score>best_score)
                if wins:
                    best_score=score if score is not None else 0.0
            counts+=reduce_sum(torch.as_tensor(local_exposure,device=device)).cpu().numpy()
            local_exposure.fill(0)
            if ledger:
                recent=ledger.flush()
            else:
                recent,slots=gather_consumed(local_consumed,effective,cursor-len(local_consumed)*world)
            if rank==0:
                consumed=np.concatenate((consumed,recent))
                if args.balance_ranks and not ledger:
                    physical_slots=np.concatenate((physical_slots,slots))
                if len(consumed)!=cursor:
                    raise ValueError("observed consumption count differs from global sampler cursor")
            local_consumed.clear()
            measured=meter.record_job()
            if rank==0:
                atomic_json(args.output/"performance.json",measured)
            state=dict(step=step,cursor=cursor,empty=empty,best_score=best_score,selection=summary,
                       execution_profile=plan["execution_profile"],execution_model_config=asdict(runtime_config),
                       checkpoint_kind="selection" if select_due else "recovery",
                       exposure=counts,contract=contract,consumed_indices=consumed,
                       reconstructed_prefix=reconstructed_prefix,resources=dict(meter.state))
            if plan["execution_profile"] in ("adaptive-remat-v1","adaptive-lag-v1"):
                state["activation_extra_gib_by_rank"]=plan["activation_extra_gib_by_rank"]
            if ledger and rank==0:
                state["view_receipt"]=ledger.receipt(consumed)
                state["view_cards"]=policy["cards"]
            elif args.balance_ranks and rank==0:
                state["physical_slots"]=physical_slots
            snapshot=args.output/f"step-{step:06d}.pt"
            save_checkpoint(snapshot,model,opt,state,config,device)
            if rank==0:
                for path in ([best,latest] if wins else [latest]):
                    publish_checkpoint(snapshot,path)
            barrier()
            model.train()
            meter.train()
    if args.defer_final_evaluation:
        if rank == 0 and not (args.output/"complete.json").exists():
            atomic_json(args.output/"training-complete.json",dict(step=step,consumed=cursor,
                        best_score=best_score,best_checkpoint="best.pt",final_evaluation="deferred"))
        barrier()
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    selected=torch.load(best,map_location="cpu",weights_only=False)
    expected_best_contract = native_contract if policy and "view_receipt" not in selected else contract
    check_checkpoint_contract(selected,expected_best_contract)
    if config_from_checkpoint(selected["model_config"]) != config:
        raise ValueError("selected checkpoint model differs from training configuration")
    model.load_state_dict(selected["model"])
    best_step=selected["step"]
    del selected
    with views.evaluation_memory(policy,rank,device):
        calibration=validate(model,val,cal,args.output/"calibration.json",device,args.eval_batch,args.workers,
                             purpose="calibration")
        result=validate(model,test,np.arange(len(test)),args.output/"synthetic-test.json",device,args.eval_batch,
                        args.workers,purpose="test")
    measured=meter.record_job()
    if rank==0:
        atomic_json(args.output/"performance.json",measured)
        exposure=[dict(N=n,K=k,mode=MODES[m],windows=int(row[0]),direct=int(row[1]),known_positive=int(row[2]))
                  for (n,k,m) in zip(*np.nonzero(counts[:,:,:,0])) for row in [counts[n,k,m]]]
        atomic_json(args.output/"consumption.json",[{k:int(v) if isinstance(v,np.integer) else v
                                                    for k,v in r.items()} for r in exposure])
        atomic_json(args.output/"complete.json",dict(step=step,consumed=cursor,best_step=best_step,
                    consumed_id_sha256=id_sequence_digest(train.table,consumed),
                    consumed_id_encoding="one ASCII window ID plus LF per consumed position",
                    reconstructed_prefix=reconstructed_prefix,
                    threshold=calibration["threshold"],root_map=result["root_map"],point_ap=result["point_ap"]))
        if (args.output/"training-complete.json").exists():
            atomic_json(args.output/"training-complete.json",dict(step=step,consumed=cursor,
                        best_score=best_score,best_checkpoint="best.pt",final_evaluation="complete"))
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


def training_config(args):
    stream_width = getattr(args, "stream_width", None)
    if args.fixture and stream_width is not None:
        raise ValueError("--stream-width is for production models; --fixture uses a fixed test model")
    modes = {SlotACERConfig.expected_mode: SlotACERConfig, ACERConfig.expected_mode: ACERConfig}
    config_class = modes[getattr(args, "normalization_mode", SlotACERConfig.expected_mode)]
    config = (config_class.fixture() if args.fixture
              else config_class.for_system(args.system, stream_width=stream_width))
    overrides = {name: getattr(args,name) for name in ("aux_reconstruction", "checkpoint_blocks", "checkpoint_decoder")
                 if getattr(args,name,None) is not None}
    for arg, field in (("patch_chunk","patch_chunk_size"),("source_chunk","source_chunk_size"),
                       ("channel_chunk","channel_chunk_size"),("time_chunk","time_chunk_size")):
        value = getattr(args,arg)
        if value is not None:
            overrides[field]=value
    if args.fixture and args.system!="F":
        raise ValueError("--fixture selects a small full architecture; --system must be F")
    return replace(config, **overrides)


def training_plan(args, world, config):
    if min(args.steps,args.microbatch,args.interval,args.global_batch,args.eval_batch,world) <= 0:
        raise ValueError("positive steps, batch sizes and interval required")
    if not 0<=args.warmup<=args.steps or args.workers<0:
        raise ValueError("invalid warmup or worker count")
    if args.global_batch%(world*args.microbatch):
        raise ValueError("global batch must be divisible by world size times physical microbatch")
    if getattr(args,"recovery_interval",0)<0 or (getattr(args,"selection_windows",None) is not None and args.selection_windows<=0):
        raise ValueError("Invalid recovery interval or selection subset size")
    profile=getattr(args,"execution_profile","recipe")
    view_file=getattr(args,"view_policy",None)
    if view_file and (world!=6 or args.global_batch!=24 or args.microbatch!=1 or not args.balance_ranks
                      or not config.aux_reconstruction or profile!="adaptive-lag-v1"):
        raise ValueError("view policy requires adaptive-lag-v1, balanced 6 ranks, global 24, microbatch 1, reconstruction")
    budgets=getattr(args,"activation_extra_gib",None)
    if budgets is None:
        budgets=[6 if profile in ("adaptive-remat-v1","adaptive-lag-v1") else 0]
    if len(budgets)==1:
        budgets=budgets*world
    if len(budgets)!=world or any(type(x) is not int or x<0 for x in budgets):
        raise ValueError("provide one nonnegative activation budget or one per global rank")
    if profile not in ("adaptive-remat-v1","adaptive-lag-v1") and any(budgets):
        raise ValueError("activation budgets require an adaptive profile")
    return dict(architecture_id=config.architecture_id,system=args.system,world_size=world,steps=args.steps,
                warmup_steps=args.warmup,global_batch=args.global_batch,microbatch=args.microbatch,
                accumulation=args.global_batch//(world*args.microbatch),scheduled_windows=args.steps*args.global_batch,
                checkpoint_interval=args.interval,lr_peak=3e-4,lr_end=3e-5,mask_version=MASK_VERSION,
                recovery_interval=getattr(args,"recovery_interval",0),
                balance_ranks=getattr(args,"balance_ranks",False),
                selection_windows=getattr(args,"selection_windows",None),
                defer_final_evaluation=getattr(args,"defer_final_evaluation",False),
                aux_reconstruction=config.aux_reconstruction,model_config=asdict(config),
                execution_profile=getattr(args,"execution_profile","recipe"),
                view_policy_sha256=policy_digest(views.read_policy(view_file)["cards"]) if view_file else None,
                activation_extra_gib_by_rank=budgets,
                execution_model_config=asdict(execution_config(config,getattr(args,"execution_profile","recipe"))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--steps",type=int,default=30000)
    p.add_argument("--warmup",type=int,default=3000)
    p.add_argument("--interval",type=int,default=2000)
    p.add_argument("--recovery-interval",type=int,default=0,
                   help="Also publish resumable snapshots on this cadence, without selection; zero disables.")
    p.add_argument("--selection-windows",type=int,help="Select checkpoints on a fixed stratified subset of the selection half.")
    p.add_argument("--defer-final-evaluation",action="store_true",
                   help="Finish after last selection and checkpoint; resume without this flag for calibration and test.")
    p.add_argument("--global-batch",type=int,default=24)
    p.add_argument("--microbatch",type=int,default=1)
    p.add_argument("--balance-ranks",action="store_true",
                   help="Redistribute only within each global update using fixed-capacity LPT.")
    p.add_argument("--eval-batch",type=int,default=1)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--patch-chunk",type=int)
    p.add_argument("--source-chunk",type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--channel-chunk",type=int)
    p.add_argument("--time-chunk",type=int)
    p.add_argument("--execution-profile",choices=("recipe","wide-tiles-v1","adaptive-remat-v1","adaptive-lag-v1"),default="recipe",
                   help="Select execution tiles and activation recomputation independently of the training contract.")
    p.add_argument("--view-policy",type=Path,help="Qualified per-rank view envelopes and allocator caps.")
    p.add_argument("--throughput-updates",type=int,default=0,
                   help="Measure this many ordinary updates, skip selection/checkpoint I/O and exit into a fresh --output.")
    p.add_argument("--throughput-warmup",type=int,default=5,help="Unmeasured updates before the bounded throughput span.")
    p.add_argument("--throughput-from-checkpoint",type=Path,help="Read-only initial training checkpoint for a throughput probe.")
    p.add_argument("--activation-extra-gib",nargs="+",type=int,
                   help="Spare-memory tier beyond full rematerialization, one shared value or one per global rank.")
    p.add_argument("--system",choices=["F"],default="F")
    p.add_argument("--normalization-mode",choices=(SlotACERConfig.expected_mode, ACERConfig.expected_mode),
                   default=SlotACERConfig.expected_mode,help="Select the versioned ACER architecture.")
    p.add_argument("--stream-width", type=int,
                   help="Width of each stream; SRSA-ACER uses 256. The route dimension is width per head.")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fixture",action="store_true",help="Use tiny test architecture and corpus")
    p.add_argument("--aux-reconstruction",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=None,
                   help="Rematerialize encoder blocks during backward (enabled by default).")
    p.add_argument("--checkpoint-decoder", action=argparse.BooleanOptionalAction, default=None,
                   help="Rematerialize chunks of the point decoder during backward (enabled by default).")
    p.add_argument("--print-plan",action="store_true",help="Show resolved settings without allocating a GPU")
    args=p.parse_args()
    if args.print_plan:
        config=training_config(args)
        print(json.dumps(training_plan(args,int(os.environ.get("WORLD_SIZE","6")),config),indent=2))
        return
    if args.dataset is None or args.output is None:
        p.error("--dataset and --output are required for training")
    run(args)


if __name__=="__main__":
    main()
