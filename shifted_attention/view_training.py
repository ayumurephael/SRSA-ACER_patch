"""Read scheduled views, audit actual visits, and preserve native training semantics."""
from contextlib import contextmanager
from hashlib import sha256
import json

import numpy as np
import torch
import torch.distributed as dist

from .data import collate
from .view_receipt import audit_update, pack_receipt
from .view_schedule import make_plan, policy_digest

PHASES = ("joint", "mixed", "mixed-swap", "mixed-packed")


def read_policy(path):
    with path.open(encoding="utf-8-sig") as file:
        policy = json.load(file)
    policy_digest(policy["cards"])
    caps = policy["allocator_caps_gib"]
    if len(caps) != 6 or any(cap <= 0 for cap in caps):
        raise ValueError("one positive allocator cap per rank is required")
    if len(policy["activation_extra_gib"]) != 6:
        raise ValueError("provide six activation budgets")
    return policy


def admit(policy, rank, device):
    if device.type != "cuda":
        return
    card = policy["cards"][rank]
    prop = torch.cuda.get_device_properties(device)
    actual = str(prop.uuid).lower().removeprefix("gpu-")
    expected = card["device_uuid"].lower().removeprefix("gpu-")
    free, total = torch.cuda.mem_get_info(device)
    if actual != expected or free < card["minimum_free_mib"] * 2**20:
        raise RuntimeError(f"rank {rank} admission failed on {actual}, free {free//2**20} MiB, expected {card}")
    torch.cuda.set_per_process_memory_fraction(policy["allocator_caps_gib"][rank] * 2**30 / total, device)


@contextmanager
def evaluation_memory(policy, rank, device):
    active = policy is not None and device.type == "cuda"
    if active:
        torch.cuda.empty_cache()
        # Old SRSA removed its cap for evaluation. On shared H100s validation
        # must obey the same bounded allocation as the corresponding train rank.
    try:
        yield
    finally:
        if active:
            torch.cuda.empty_cache()
            cap = policy["allocator_caps_gib"][rank]
            torch.cuda.set_per_process_memory_fraction(cap * 2**30 / torch.cuda.get_device_properties(device).total_memory, device)


class ViewWindows:
    def __init__(self, corpus):
        self.corpus = corpus

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, key):
        ordinal, index, kind, phase = key
        return phase, kind, self.corpus[(ordinal, index)]


def collate_view(rows):
    (phase, kind, window), = rows
    return phase, kind, collate([window])


def read_update(iterator, native_count, enabled):
    if not enabled:
        return "native", ["joint"] * native_count, [next(iterator) for _ in range(native_count)]
    first = next(iterator)
    phase = first[0]
    tasks = [first] + [next(iterator) for _ in range(3 if phase == "joint" else 4)]
    if any(other != phase for other, _, _ in tasks):
        raise ValueError("loader crossed an update boundary")
    return phase, [kind for _, kind, _ in tasks], [batch for _, _, batch in tasks]


class ViewLedger:
    def __init__(self, blocks, table, config, policy):
        self.blocks = blocks
        self.table = table
        self.config = config
        self.policy = policy
        self.digest = policy_digest(policy["cards"])
        self.pending = []
        self.native_prefix = 0
        self.addresses = np.empty((0,2), dtype=np.uint8)
        self.phases = np.empty(0, dtype=np.uint8)

    def restore(self, saved, expected):
        if not np.array_equal(expected, saved["consumed_indices"]):
            raise ValueError("restored windows differ from the canonical sampler")
        receipt = saved.get("view_receipt")
        if receipt is None:
            self.native_prefix = len(expected)
            slots = np.asarray(saved["physical_slots"], dtype=np.uint32)
            if slots.shape != expected.shape or not np.all(np.sort(slots.reshape(-1,24), axis=1) == np.arange(24)):
                raise ValueError("old rank membership is invalid")
            address = ((slots // 4) * 5 + slots % 4).astype(np.uint8)
            self.addresses = np.column_stack((address,address))
            self.phases = np.zeros(len(expected)//24, dtype=np.uint8)
        else:
            self.native_prefix = receipt["native_prefix"]
            self.addresses = receipt["addresses"]
            self.phases = receipt["phase_codes"]
            rebuilt = pack_receipt(self.digest, expected, self.addresses, self.phases)
            if (receipt["version"] != rebuilt["version"] or receipt["policy"] != self.digest
                    or receipt["cursor"] != len(expected) or receipt["sha256"] != rebuilt["sha256"]):
                raise ValueError("invalid or incompatible checkpoint view receipt")

    def observe(self, phase, batches, kinds, chosen):
        visits = []
        for batch, kind, (mask, _, _) in zip(batches, kinds, chosen):
            visits.append((int(batch["ordinal"].item()), int(batch["index"].item()), kind,
                           sha256(mask.numpy().tobytes()).hexdigest()))
        self.pending.append((phase,visits))

    def flush(self):
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, self.pending)
        indices, addresses, phases = [], [], []
        if dist.get_rank() == 0:
            for turn in zip(*parts, strict=True):
                start, block = next(self.blocks)
                phase, plan = make_plan(self.table, block, self.config, self.policy["cards"])
                if any(seen_phase != phase for seen_phase,_ in turn):
                    raise ValueError("schedule changed between reading and checkpoint")
                ids, addr = audit_update(start, block, plan, [seen for _,seen in turn])
                indices.append(ids)
                addresses.append(addr)
                phases.append(PHASES.index(phase))
            self.addresses = np.concatenate((self.addresses, *addresses))
            self.phases = np.concatenate((self.phases, np.asarray(phases,dtype=np.uint8)))
        self.pending.clear()
        return np.concatenate(indices) if indices else None

    def receipt(self, consumed):
        result = pack_receipt(self.digest, consumed, self.addresses, self.phases)
        result["native_prefix"] = self.native_prefix
        del result["indices"]  # canonical indices already occupy a top-level checkpoint field
        return result
