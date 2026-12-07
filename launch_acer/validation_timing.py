"""Estimate validation and checkpoint wall time on the admitted six GPUs using selection data only."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from shifted_attention.config import SlotACERConfig
from shifted_attention.data import Corpus, apportion, atomic_json, validation_halves
from shifted_attention.model import SRSAACER
from shifted_attention.train import execution_config, publish_checkpoint, save_checkpoint
from shifted_attention.validation import validate


def stratified_samples(table, selection, sizes, seed):
    """Disjoint, proportional draws by width, observed-length bin and operating mode."""
    rows = table[selection]
    length_bin = np.searchsorted([256, 512, 1024, 2048, 4096], rows["t"])
    keys = np.stack([rows["n"], length_bin, rows["mode"]], axis=1)
    unique, labels = np.unique(keys, axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(selection[labels == i]) for i in range(len(unique))]
    left = np.array([len(group) for group in groups])
    offsets = np.zeros_like(left)
    if any(size <= 0 for size in sizes) or sum(sizes) > len(selection):
        raise ValueError("timing subsets must be positive and fit in selection")
    result = []
    for size in sizes:
        quota = apportion(left, size)
        subset = np.sort(np.concatenate([g[start:start + count]
                        for g, start, count in zip(groups, offsets, quota)]))
        offsets += quota
        left -= quota
        result.append((subset, quota.tolist()))
    return unique.tolist(), result


def synchronize(device):
    torch.cuda.synchronize(device)
    dist.barrier()


def max_seconds(start, device):
    synchronize(device)
    value = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def estimate(rows, warmup_seconds, windows):
    """Marginal time from disjoint small/large pilot runs; report replicate variability."""
    small, *large = rows
    n0, t0 = small["windows"], small["seconds"]
    rates = []
    for row in large:
        n, seconds = row["windows"], row["seconds"]
        # Warmup includes cold compile and I/O, so cannot stand alone as startup credit.
        # Allow at most half of the measured small-run time as an alternative startup
        # credit. Take the slower of that estimate and the observed marginal rate.
        credit = min(warmup_seconds, t0 * .5)
        rates.append(max((seconds - t0) / (n - n0), (seconds - credit) / n))
    median = float(np.median(rates))
    upper = max(rates) * 1.20  # explicit engineering headroom, not a confidence bound
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("invalid validation scaling estimate")
    startup = max(0., max(r["seconds"] - upper * r["windows"] for r in rows))
    return dict(target_windows=windows, marginal_seconds_per_window=rates,
                median_seconds_per_window=median, upper_seconds_per_window=upper,
                startup_seconds=startup, nominal_seconds=t0 + median * (windows - n0),
                budget_seconds=startup + upper * windows)


def checkpoint_cost(model, cfg, directory, device):
    opt = torch.optim.AdamW(model.decay_parameter_groups(.05), lr=3e-4)
    path = directory / "timing-snapshot.pt"
    # Match optimizer serialization after the final update without training or modifying weights.
    if dist.get_rank() == 0:
        for par in model.parameters():
            if par.requires_grad:
                opt.state[par] = dict(step=torch.tensor(30000.), exp_avg=torch.zeros_like(par),
                                      exp_avg_sq=torch.zeros_like(par))
    state = dict(step=30000, cursor=720000, consumed_indices=np.arange(720000, dtype=np.int64))
    synchronize(device)
    started = time.perf_counter()
    save_checkpoint(path, model, opt, state, cfg, device)
    if dist.get_rank() == 0:
        publish_checkpoint(path, directory / "latest.pt")
        publish_checkpoint(path, directory / "best.pt")
        with path.open("rb") as f:
            os.fsync(f.fileno())
    seconds = max_seconds(started, device)
    return dict(seconds=seconds, bytes=path.stat().st_size, saves=30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--small", type=int, default=420)
    p.add_argument("--large", type=int, default=1680)
    p.add_argument("--replicates", type=int, default=2)
    args = p.parse_args()
    if args.small < 84 or args.large < 2 * args.small or args.replicates < 2:
        raise ValueError("need small >=84, large >=2*small and at least two large repetitions")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    policy = json.loads(args.policy.read_text())
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = SlotACERConfig()
    if (dist.get_world_size() != 6 or policy["sha"] != sha
            or policy["architecture_id"] != cfg.architecture_id
            or policy["normalization_mode"] != cfg.normalization_mode):
        raise ValueError("timing must use the six admitted GPUs and matching deployed model")
    props = torch.cuda.get_device_properties(device)
    uuid = "GPU-" + str(props.uuid).lower().removeprefix("gpu-")
    if uuid.lower() != policy["cards"][rank]["device_uuid"].lower() or "H100" not in props.name:
        raise ValueError("timing rank-to-device assignment differs from geometry receipt")
    torch.cuda.set_per_process_memory_fraction(policy["allocator_caps_gib"][rank] * 2**30 / props.total_memory,
                                               device)
    torch.manual_seed(17)
    model = SRSAACER(execution_config(cfg, "adaptive-lag-v1"), execution_profile="adaptive-lag-v1",
                     activation_extra_gib=policy["activation_extra_gib"][rank]).to(device).eval()
    corpus = Corpus(args.dataset / "validation")
    select, calibrate = validation_halves(corpus.table)
    if (len(select), len(calibrate)) != (168000, 168000):
        raise ValueError("unexpected validation release size")
    sizes = [84] + 2 * [args.small, *([args.large] * args.replicates)]
    strata, samples = stratified_samples(corpus.table, select, sizes, 20261207)
    runs = iter(samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    work = tempfile.TemporaryDirectory(prefix=".timing-", dir=args.output.parent) if rank == 0 else None
    shared = [work.name if work else None]
    dist.broadcast_object_list(shared, src=0)
    root = Path(shared[0])

    def measure(purpose, label):
        indices, counts = next(runs)
        synchronize(device)
        start = time.perf_counter()
        summary = validate(model, corpus, indices, root / (label + ".json"), device, 2, 1, purpose=purpose)
        seconds = max_seconds(start, device)
        if summary["denominators"]["windows"] != len(indices):
            raise RuntimeError("incomplete pilot")
        if rank == 0:
            print(f"{label} {len(indices)} selection windows {seconds:.2f}s", flush=True)
        return dict(windows=len(indices), seconds=seconds, strata_counts=counts,
                    ids_sha256=hashlib.sha256(corpus.table["id"][indices].tobytes()).hexdigest())

    try:
        warmup = measure("selection", "warmup")
        measured = {}
        for purpose in ("selection", "test"):
            # Both purposes receive only selection indices. Test mode measures actual
            # gzip/ancestor-tally export; its pilot scores never leave the temp folder.
            measured[purpose] = [measure(purpose, f"{purpose}-{i}") for i in range(1 + args.replicates)]
        selection = estimate(measured["selection"], warmup["seconds"], 168000)
        test = estimate(measured["test"], warmup["seconds"], 336000)
        checkpoint = checkpoint_cost(model, cfg, root, device)
        # Calibration adds one quantile over healthy window peaks to the same SQL path.
        # Include warmup once, a 10 min fixed I/O/startup allowance, and repeated save cost.
        overhead = (warmup["seconds"] + 5 * selection["budget_seconds"] + test["budget_seconds"]
                    + 30 * 1.25 * checkpoint["seconds"] + 600) / 3600
        if rank == 0:
            atomic_json(args.output, dict(sha=sha, normalization_mode=cfg.normalization_mode,
                        architecture_id=cfg.architecture_id, uuids=[c["device_uuid"] for c in policy["cards"]],
                        validation_manifest=corpus.meta["manifest_sha256"], seed=17, world_size=6,
                        eval_batch=2, workers=1, pilot_weights="seed-17 initialization",
                        measured_data="validation selection only", strata=strata,
                        stratum_columns=["width", "length_bin_index", "mode_id"],
                        length_bin_upper_edges=[256,512,1024,2048,4096], warmup=warmup, measured=measured,
                        selection=selection, synthetic_test=test, checkpoint=checkpoint,
                        selection_passes=4, calibration_passes=1, synthetic_test_passes=1,
                        projection_headroom=.20, checkpoint_headroom=.25, fixed_allowance_seconds=600,
                        limitations="Pilot cardinality, trained score diversity, workload contention and final test I/O may differ.",
                        overhead_budget_hours=overhead))
        dist.barrier()
    finally:
        if work is not None:
            work.cleanup()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
