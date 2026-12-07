"""Post-run or sampler-only coverage audit using the generator's private receipts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import Corpus, atomic_json, build_index
from .config import config_from_checkpoint
from .rank_balance import RANK_BALANCE_VERSION, SHAPE_BALANCE_VERSION, rank_offsets
from .train import id_sequence_digest, prior_indices
from .replacement_sampling import SAMPLER_VERSION, is_replacement


QUALITY = (
    "no_visible_root", "only_propagation_visible", "no_time_witness",
    "all_positive_rows_thinned", "new_propagation_onset_after_last_event", "right_censored",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def counts_by_cell(corpus, indices, released):
    """Join a sampled index multiset to ID-checked receipts in shard order."""
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
        raise ValueError("expected one or more integer training indices")
    if int(indices.min()) < 0 or int(indices.max()) >= len(corpus):
        raise ValueError("training index outside released manifest")
    multiplicity = np.bincount(indices.astype(np.int64), minlength=len(corpus))
    cells = {(n,k,m): Counter() for n,k,m,_ in released["cells"]}
    template_keys = sorted({tuple(row[:-1]) for field in ("focal_counts","event_counts")
                            for row in released[field]})
    templates = {key: Counter() for key in template_keys}
    axes = {n: np.zeros((2,n), dtype=np.int64) for n,_,_ in cells}
    replacement = is_replacement(corpus.table)
    geometry = {}
    roles = Counter()
    seen = 0
    for shard_number, name in enumerate(corpus.meta["shards"]):
        path = Path(name)
        if path.parent != Path("shards") or path.suffix != ".tar":
            raise ValueError(f"invalid generator shard name {name}")
        receipt = read_json(corpus.split/"receipts"/path.with_suffix(".json").name)
        rows = receipt["rows"]
        if receipt["public"] != name or not rows or seen+len(rows) > len(corpus):
            raise ValueError(f"receipt does not match manifest shard {name}")
        records = corpus.table[seen:seen+len(rows)]
        if not np.all(records["shard"] == shard_number):
            raise ValueError(f"receipt row count differs from manifest for {name}")
        for offset, row in enumerate(rows):
            if row["id"].encode("ascii") != records["id"][offset]:
                raise ValueError(f"receipt ID differs from indexed manifest at row {seen+offset}")
            visits = int(multiplicity[seen+offset])
            if not visits:
                continue
            key = row["N"], row["K"], row["mode"]
            cell = cells[key]
            cell["windows"] += visits
            cell["direct"] += visits * len(row["raw"])
            cell["known_positive"] += visits * len(row["known"])
            if replacement:
                # Private diagnostics only. A window's witnesses, visibility and point
                # labels never decide whether the sampler takes that window.
                sample = row["recipe_audit"]
                bucket = int(records["duration_bin"][offset])
                w = int(records["w"][offset])
                branch = ("reference","sustained")[int(records["recipe"][offset])-1]
                if (sample["w"] != w or sample["t"] != int(records["t"][offset])
                        or sample["recipe"] != branch or row["primary_duration_bin"] != bucket):
                    raise ValueError(f"replacement receipt geometry differs from manifest for {name}")
                group = key[0], sample["recipe"], bucket, w
                exposure = geometry.setdefault(group, Counter())
                exposure["windows"] += visits
                for metric in ("t","positive","known","known_labels","eroded","single_point","witnessed_first"):
                    exposure[metric] += visits * int(sample[metric])
                exposure["direct_roots"] += visits * len(row["raw"])
                exposure["known_roots"] += visits * len(row["known"])
                positive, t = sample["positive"], sample["t"]
                exposure["all_positive"] += visits * int(positive == t)
                exposure["high_mixed"] += visits * int(t <= 2 * positive < 2 * t)
                exposure["known_high_mixed"] += visits * int(t <= 2 * positive < 2 * t and 2 * sample["known"] >= t)
                if sample["recipe"] == "sustained":
                    roles[(key[0], sample["role"], bool(key[1]))] += visits
            for axis, field in enumerate(("raw","known")):
                axes[key[0]][axis,row[field]] += visits
            quality = row.get("quality",{})
            if "quality_flags" in released and set(QUALITY)-quality.keys():
                raise ValueError(f"missing declared visibility fields in receipt {name}")
            for field in QUALITY:
                if field in quality:
                    cell[field] += visits * int(quality[field])
                    cell[(field,"recorded")] += visits
            if row["focal"]:
                layer, kind, _ = row["focal"]
                ticket = templates[key + (layer,kind)]
                ticket["designated"] += visits
                ticket["designated_witnessed"] += visits * int(row["focal_witness"])
            occurrences, witnessed = set(), set()
            for event in row["events"]:
                # Older receipts have three columns and a window-level target witness.
                layer, kind, visible = event[:3]
                item = key + (layer,kind)
                template = templates[item]
                template["events"] += visits
                template["events_witnessed"] += visits * int(visible)
                occurrences.add(item)
                if visible:
                    witnessed.add(item)
            for item in occurrences:
                templates[item]["windows"] += visits
            for item in witnessed:
                templates[item]["windows_witnessed"] += visits
        seen += len(rows)
    if seen != len(corpus) or sum(c["windows"] for c in cells.values()) != len(indices):
        raise ValueError("receipt join did not cover the complete manifest and selection")
    cell_rows = []
    for (n,k,mode), c in sorted(cells.items()):
        cell_rows.append(dict(N=n,K=k,mode=mode,windows=c["windows"],direct=c["direct"],
                              known_positive=c["known_positive"],quality={
                                  f: dict(count=c[f] if c[(f,"recorded")] else None,
                                          denominator=c[(f,"recorded")],
                                          fraction=c[f]/c[(f,"recorded")] if c[(f,"recorded")] else None)
                                  for f in QUALITY}))
    fields = ("designated","designated_witnessed","events","events_witnessed",
              "windows","windows_witnessed")
    template_rows = [dict(N=n,K=k,mode=m,layer=layer,template=kind,
                          **{f: count[f] for f in fields})
                     for (n,k,m,layer,kind),count in sorted(templates.items())]
    witness_unit = ("target_root_witness_in_window" if "events_with_witnessed_root" in released
                    else "direct_witness_within_event")
    result = dict(cells=cell_rows,templates=template_rows,template_witness_definition=witness_unit,
                  root_exposure={n:dict(raw=v[0].tolist(),known=v[1].tolist()) for n,v in axes.items()})
    if replacement:
        result.update(sampler_version=SAMPLER_VERSION,
                      replacement_geometry=[dict(N=n,recipe=recipe,duration_bin=d,w=w,**totals)
                          for (n,recipe,d,w),totals in sorted(geometry.items())],
                      sustained_roles=[dict(N=n,role=role,fault=fault,windows=count)
                          for (n,role,fault),count in sorted(roles.items())])
    return result


def audit(dataset, seed, budget, checkpoint_dir=None):
    split = Path(dataset)/"train"
    build_index(split)
    corpus = Corpus(split)
    release = read_json(split/"audit.json")
    manifest_hash = corpus.meta["manifest_sha256"]
    expected = prior_indices(corpus.table,seed,budget,budget)
    expected_hash = id_sequence_digest(corpus.table,expected)
    result = dict(seed=seed,budget=budget,visits=budget,release_manifest_sha256=manifest_hash,
                  scheduled_prefix_sha256=expected_hash,id_sequence_sha256=expected_hash,source="sampler_only")
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        complete = read_json(checkpoint_dir/"complete.json")
        snapshot = torch.load(checkpoint_dir/"latest.pt",map_location="cpu",weights_only=False)
        contract = snapshot["contract"]
        if is_replacement(corpus.table) and contract.get("sampler_version") != SAMPLER_VERSION:
            raise ValueError("unrecognized replacement sampling version")
        cursor = snapshot["cursor"]
        if (contract["seed"] != seed or contract["dataset"][0] != manifest_hash
                or contract["steps"]*contract["global_batch"] != budget
                or snapshot["step"] != contract["steps"] or complete["step"] != snapshot["step"]
                or complete["consumed"] != cursor or snapshot["empty"] < 0
                or cursor != budget + snapshot["empty"]*contract["global_batch"]):
            raise ValueError("completed checkpoint belongs to a different schedule or release")
        if cursor > budget:
            # Globally empty attempts advance the sampler without advancing the optimizer.
            expected = prior_indices(corpus.table,seed,budget,cursor)
            expected_hash = id_sequence_digest(corpus.table,expected)
        actual = snapshot["consumed_indices"]
        if (not np.array_equal(actual,expected) or complete["consumed_id_sha256"] != expected_hash
                or complete["reconstructed_prefix"] != snapshot["reconstructed_prefix"]):
            raise ValueError("recorded consumption differs from sampler or completion marker")
        if contract.get("rank_assignment","").startswith("guarded-views:"):
            from .view_receipt import pack_receipt
            from .view_schedule import make_plan, policy_digest
            from .view_training import PHASES
            cards=snapshot["view_cards"]
            digest=policy_digest(cards)
            receipt=snapshot["view_receipt"]
            phases,addresses=receipt["phase_codes"],receipt["addresses"]
            verified=pack_receipt(digest,actual,addresses,phases)
            if (verified["sha256"]!=receipt["sha256"] or receipt["policy"]!=digest
                    or contract["rank_assignment"]!="guarded-views:"+digest):
                raise ValueError("view assignment digest differs from observed visits")
            cfg=config_from_checkpoint(contract["model_config"])
            for turn,indices in enumerate(actual.reshape(-1,24)):
                if turn*24 < receipt["native_prefix"]:
                    native=rank_offsets(corpus.table,indices,6,4,config=cfg if is_replacement(corpus.table) else None)
                    phase="joint"
                    groups=[[(int(i),"joint") for i in row] for row in native]
                else:
                    phase,groups=make_plan(corpus.table,indices,cfg,cards)
                planned=np.full((24,2),255,dtype=np.uint8)
                for rank,group in enumerate(groups):
                    for pos,(slot,kind) in enumerate(group):
                        if kind!="masked":planned[slot,0]=5*rank+pos
                        if kind!="clean":planned[slot,1]=5*rank+pos
                if phases[turn]!=PHASES.index(phase) or not np.array_equal(planned,addresses[turn*24:turn*24+24]):
                    raise ValueError("observed physical views differ from qualified plan")
            result["rank_assignment"]=dict(version=contract["rank_assignment"],verified_visits=int(cursor),
                                           receipt_sha256=receipt["sha256"])
        elif "rank_assignment" in contract:
            version = contract["rank_assignment"]
            if version not in (RANK_BALANCE_VERSION, SHAPE_BALANCE_VERSION):
                raise ValueError("unrecognized rank assignment version")
            config = config_from_checkpoint(contract["model_config"]) if version == SHAPE_BALANCE_VERSION else None
            slots = snapshot["physical_slots"]
            world, batch = contract["world"], contract["global_batch"]
            if slots.shape != (cursor,):
                raise ValueError("observed physical rank ledger length disagrees with sampler")
            for start in range(0,cursor,batch):
                assignment = rank_offsets(corpus.table, actual[start:start+batch], world, batch//world,
                                          config=config, microbatch=contract["microbatch"])
                if not np.array_equal(slots[start:start+batch],np.argsort(assignment.reshape(-1))):
                    raise ValueError("observed physical rank slots differ from sampler assignment")
            result["rank_assignment"] = dict(version=version, verified_visits=int(cursor),
                physical_slots_sha256=hashlib.sha256(slots.astype("<u4",copy=False).tobytes()).hexdigest())
        result.update(source="completed_training",visits=int(cursor),id_sequence_sha256=expected_hash,
                      reconstructed_prefix=int(snapshot["reconstructed_prefix"]))
        del snapshot
    result.update(counts_by_cell(corpus,expected,release))
    if checkpoint_dir is not None:
        keys = ("N","K","mode","windows","direct","known_positive")
        measured = sorted(tuple(r[x] for x in keys) for r in read_json(checkpoint_dir/"consumption.json"))
        joined = sorted(tuple(r[x] for x in keys) for r in result["cells"] if r["windows"])
        if joined != measured:
            raise ValueError("receipt exposure differs from directly observed training batches")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--budget",type=int,default=720_000)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.budget <= 0:
        p.error("budget must be positive")
    result = audit(args.dataset,args.seed,args.budget,args.checkpoint_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,result)


if __name__ == "__main__":
    main()
