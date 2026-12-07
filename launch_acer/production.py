"""Launch from the exact published commit. Each probe starts from step zero in a fresh output."""
import argparse, json, math, os, subprocess, sys
from pathlib import Path

RECIPE=["--normalization-mode","slot_channel_time","--system","F","--stream-width","256","--seed","17","--steps","30000","--warmup","3000",
        "--global-batch","24","--microbatch","1","--eval-batch","2","--workers","1","--interval","8000",
        "--recovery-interval","1000","--channel-chunk","16","--source-chunk","128","--time-chunk","64",
        "--patch-chunk","8","--checkpoint-blocks","--checkpoint-decoder","--balance-ranks",
        "--aux-reconstruction","--execution-profile","adaptive-lag-v1"]

def admission(receipt,sha,validation):
    if receipt["measured_updates"]<50 or receipt["warmup_updates"]<5:
        raise ValueError("need at least 50 measured updates after five warmup")
    rows=receipt["ranks"]
    if {r["rank"] for r in rows}!=set(range(6)) or len(rows)!=6 or any(r["git_commit"]!=sha for r in rows):
        raise ValueError("six distinct ranks must probe the production commit")
    dt=receipt["mean_seconds_per_update"]
    if not math.isfinite(dt) or dt<=0:raise ValueError("invalid measured speed")
    extra = validation["overhead_budget_hours"]
    if (validation["sha"] != sha or validation["normalization_mode"] != "slot_channel_time"
            or not math.isfinite(extra) or extra <= 0):
        raise ValueError("missing measured evaluation and checkpoint budget for this version")
    training = dt * 30000 / 3600
    forecast = training * 1.10 + extra
    if forecast > 72:
        raise RuntimeError(f"72h admission FAILED: {forecast:.2f}h with {dt:.4f}s/update, {extra:.2f}h overhead budget")
    return {"mean_seconds_per_step":dt,"pure_training_hours":training,"overhead_budget_hours":extra,
            "throughput_margin_fraction":.10,"conservative_hours":forecast}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["probe","train","resume"])
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--sha",required=True);p.add_argument("--dataset",type=Path, required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--receipt",type=Path);p.add_argument("--warmup",type=int,default=8)
    p.add_argument("--updates",type=int,default=96)
    args=p.parse_args()
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if head!=args.sha or subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():raise RuntimeError("dirty or wrong deployment SHA")
    policy=json.loads(args.policy.read_text())
    if policy["sha"]!=head or (policy["architecture_id"]!="srsa-acer-patch-w256-v2" or policy.get("normalization_mode")!="slot_channel_time") or len(policy["stress"])!=6:
        raise ValueError("admission geometry receipt differs from source or device count")
    if json.loads((args.dataset/"train/_SUCCESS").read_text())["training_edition"]!="replacement-2016k-v2":
        raise ValueError("wrong corpus")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1",
             PYTHONDONTWRITEBYTECODE="1",CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=",".join(c["device_uuid"] for c in policy["cards"]))
    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=6","-m","shifted_attention.train",
         "--dataset",str(args.dataset),"--output",str(args.output),*RECIPE,"--view-policy",str(args.policy),
         "--activation-extra-gib",*map(str,policy["activation_extra_gib"])]
    if args.mode=="probe":
        cmd.extend(["--throughput-warmup",str(args.warmup),"--throughput-updates",str(args.updates)])
    else:
        if args.receipt is None:raise ValueError("timing receipt required")
        probe_run=json.loads((args.receipt.parent/"run.json").read_text())
        measured=probe_run["plan"]
        if (measured["view_policy"]!=policy or measured["model_config"].get("normalization_mode")!="slot_channel_time" or measured["world_size"]!=6 or measured["global_batch"]!=24
                or measured["steps"]!=30000 or not measured["aux_reconstruction"]):
            raise ValueError("timing receipt was not collected with the admitted dual-view recipe")
        qroot=args.policy.parent
        reports = [qroot/"ddp.json", qroot/"kernel-gpu.json",
                   *(qroot/"heads"/f"head-bf16-rank-{r}.json" for r in range(6))]
        for path in reports:
            result = json.loads(path.read_text())
            if not result["passed"] or result.get("normalization_mode") != "slot_channel_time":
                raise ValueError(f"Missing dual-axis qualification in {path}")
        validation = json.loads((qroot/"validation-timing.json").read_text())
        if (validation.get("uuids") != [c["device_uuid"] for c in policy["cards"]]
                or validation.get("world_size") != 6 or validation.get("eval_batch") != 2
                or validation.get("workers") != 1 or validation.get("architecture_id") != policy["architecture_id"]):
            raise ValueError("evaluation timing does not match the production workload")
        decision=admission(json.loads(args.receipt.read_text()),head,validation)
        if args.mode=="train" and args.output.exists():raise FileExistsError(args.output)
        if args.mode=="resume":
            if not (args.output/"latest.pt").is_file():raise FileNotFoundError("no checkpoint")
            cmd.append("--resume")
        args.output.mkdir(exist_ok=True,parents=True)
        (args.output/"admission.json").write_text(json.dumps(dict(**decision,sha=head,command=cmd,
            policy=str(args.policy),measurement=str(args.receipt)),indent=2))
        cmd=["flock","-n",str(args.output/".training.lock"),*cmd]
    os.execvpe(cmd[0],cmd,env)
if __name__=="__main__":main()
