"""Launch from the exact published commit. Each probe starts from step zero in a fresh output."""
import argparse, json, math, os, subprocess, sys
from pathlib import Path

RECIPE=["--system","F","--stream-width","256","--seed","17","--steps","30000","--warmup","3000",
        "--global-batch","24","--microbatch","1","--eval-batch","2","--workers","1","--interval","8000",
        "--recovery-interval","1000","--channel-chunk","16","--source-chunk","128","--time-chunk","64",
        "--patch-chunk","8","--checkpoint-blocks","--checkpoint-decoder","--balance-ranks",
        "--aux-reconstruction","--execution-profile","adaptive-lag-v1"]

def admission(receipt,sha):
    if receipt["measured_updates"]<50 or receipt["warmup_updates"]<5:
        raise ValueError("need at least 50 measured updates after five warmup")
    rows=receipt["ranks"]
    if {r["rank"] for r in rows}!=set(range(6)) or len(rows)!=6 or any(r["git_commit"]!=sha for r in rows):
        raise ValueError("six distinct ranks must probe the production commit")
    dt=receipt["mean_seconds_per_update"]
    if not math.isfinite(dt) or dt<=0:raise ValueError("invalid measured speed")
    # Prior SRSA slowest complete 168k selection ~1.05h. Seven 168k-equivalent passes.
    # Reserve 12h (7 passes, I/O, final evaluation) and add 10% to measured training time.
    forecast=dt*30000/3600*1.10+12
    if forecast>72:raise RuntimeError(f"72h admission FAILED: {forecast:.2f}h conservative ETA, {dt:.4f}s/step")
    return {"mean_seconds_per_step":dt,"pure_training_hours":dt*30000/3600,"overhead_budget_hours":12,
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
    if policy["sha"]!=head or policy["architecture_id"]!="srsa-acer-patch-w256-v1" or len(policy["stress"])!=6:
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
        if (measured["view_policy"]!=policy or measured["world_size"]!=6 or measured["global_batch"]!=24
                or measured["steps"]!=30000 or not measured["aux_reconstruction"]):
            raise ValueError("timing receipt was not collected with the admitted dual-view recipe")
        qroot=args.policy.parent
        if not json.loads((qroot/"ddp.json").read_text())["passed"] or not json.loads((qroot/"kernel-gpu.json").read_text())["passed"]:
            raise ValueError("DDP or numerical kernel qualification failed")
        if not all(json.loads((qroot/"heads"/f"head-bf16-rank-{r}.json").read_text())["passed"] for r in range(6)):
            raise ValueError("mixed-precision head failed on at least one rank")
        decision=admission(json.loads(args.receipt.read_text()),head)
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
