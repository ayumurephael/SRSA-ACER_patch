"""Bounded measurement around the formal train loop, writing only a fresh directory."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
import subprocess
import numpy as np

import torch
import torch.distributed as dist

from .data import atomic_json
from .lag_vjp import backend_for


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()


def fresh_output(path, rank):
    error = [None]
    if rank == 0:
        try:
            path.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            error[0] = str(exc)
    if dist.is_initialized():
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise FileExistsError(f"throughput measurements require a fresh output directory: {error[0]}")


def runtime_identity(device, profile):
    package = Path(__file__).resolve().parent
    digest = sha256()
    for p in sorted(package.rglob("*.py")):
        digest.update(p.relative_to(package).as_posix().encode() + b"\0")
        digest.update(sha256(p.read_bytes()).digest())
    try:
        revision = subprocess.run(["git","-C",str(package.parent),"rev-parse","HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    try:
        triton_version = version("triton")
    except PackageNotFoundError:
        triton_version = None
    return dict(git_commit=revision,package_sha256=digest.hexdigest(),
                triton_kernel_sha256=sha256((package/"_lag_triton.py").read_bytes()).hexdigest(),
                torch_version=str(torch.__version__),triton_version=triton_version,
                eligible_lag_backend=backend_for(device) if profile=="adaptive-lag-v1" else "native")


class ThroughputMeasurement:
    def __init__(self, args, device, rank, world, initial_step):
        self.warmup=args.throughput_warmup
        self.updates=args.throughput_updates
        self.initial=initial_step
        if self.warmup<0 or self.updates<=0 or initial_step+self.warmup+self.updates>args.steps:
            raise ValueError("throughput measurement must fit inside the original step schedule")
        self.device,self.rank,self.world=device,rank,world
        self.output=args.output
        self.profile=args.execution_profile
        self.start=None
        self.intervals=[]
        self.views=[]
        self.events=[]
        if self.warmup==0:
            self.begin()

    def begin(self):
        _sync(self.device)
        if self.device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start=self.previous=perf_counter()

    def view_start(self,kind,shape):
        if self.start is None or self.device.type!="cuda":
            return None
        events=tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        events[0].record()
        self.events.append((kind,tuple(shape),events))
        return events

    def finished(self,step,cursor):
        updates=step-self.initial
        if updates==self.warmup:
            self.begin()
        if updates>self.warmup:
            # Only synchronize on bounded probes; production remains asynchronous.
            if self.device.type=="cuda":
                torch.cuda.synchronize(self.device)
            now=perf_counter()
            self.intervals.append(now-self.previous)
            for kind, shape, (start,forward,backward) in self.events:
                self.views.append(dict(step=step,kind=kind,shape=shape,
                                       forward_ms=start.elapsed_time(forward),
                                       backward_ms=forward.elapsed_time(backward)))
            self.events.clear()
            self.previous=now
        if updates!=self.warmup+self.updates:
            return False
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        seconds=perf_counter()-self.start
        local=dict(rank=self.rank,seconds=seconds,step_wall_seconds=self.intervals,views=self.views,
                   allocated_mib=torch.cuda.max_memory_allocated(self.device)/2**20 if self.device.type=="cuda" else 0,
                   reserved_mib=torch.cuda.max_memory_reserved(self.device)/2**20 if self.device.type=="cuda" else 0,
                   **runtime_identity(self.device,self.profile))
        rows=[local]
        if dist.is_initialized():
            rows=[None]*self.world
            dist.all_gather_object(rows,local)
        if self.rank==0:
            wall=max(r["seconds"] for r in rows)
            atomic_json(self.output/"throughput.json",
                        dict(profile=self.profile,start_step=self.initial,first_measured_step=self.initial+self.warmup+1,
                             last_measured_step=step,warmup_updates=self.warmup,measured_updates=self.updates,cursor=cursor,
                             max_rank_seconds=wall,mean_seconds_per_update=wall/self.updates,
                             p50_max_rank_step_seconds=float(np.median(np.max([r["step_wall_seconds"] for r in rows],axis=0))),
                             p95_max_rank_step_seconds=float(np.quantile(np.max([r["step_wall_seconds"] for r in rows],axis=0),.95)),
                             ranks=rows))
        return True
