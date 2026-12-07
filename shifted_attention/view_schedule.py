"""Deterministic split-top-six scheduling subject to rank-specific measured shape limits."""
from functools import lru_cache
import hashlib
import json
import numpy as np
from .profiling import forward_flops
from .rank_balance import rank_offsets

POLICY_VERSION = "scope6-top6-guarded-v1"
KINDS = ("joint","clean","masked")


def policy_digest(cards):
    if len(cards)!=6 or len({r["device_uuid"] for r in cards})!=6:
        raise ValueError("need six distinct qualified devices in logical rank order")
    for card in cards:
        if card["minimum_free_mib"]<=0 or not card["evidence"]:
            raise ValueError("need independently established memory floor and qualification evidence")
        if set(card["limits"])!=set(KINDS):
            raise ValueError("each card needs separate measured joint, clean and masked shape envelopes")
        for bounds in [*card["limits"].values(),card.get("fallback_joint_limits",[])]:
            if any(t<=0 or n<=0 for t,n in bounds):raise ValueError("invalid shape envelope")
    text=json.dumps([POLICY_VERSION,cards],sort_keys=True,separators=(",",":"))
    return hashlib.sha256(text.encode()).hexdigest()


def admit_devices(cards,current):
    """current must be a fresh {GPU UUID: free MiB} snapshot before starting/resuming."""
    policy_digest(cards)
    for card in cards:
        if current.get(card["device_uuid"],-1)<card["minimum_free_mib"]:
            raise RuntimeError("GPU memory admission failed for "+card["device_uuid"])


@lru_cache(maxsize=8192)
def view_work(cfg,t,n):
    p=(t+cfg.patch_width-1)//cfg.patch_width
    f=forward_flops(cfg,1,t,n,round(n*(.15*p-.15**p)))
    extra=f.get("slot_replay_work",0)
    return dict(joint=f["joint"]+extra,clean=f["total"]+extra,masked=f["auxiliary"]+f["tokenizer"])


def _permutation(compatible):
    """Keep identical queues when possible, then find a full rank-to-queue matching."""
    def solve(r,chosen):
        if r==6:return chosen
        for j in (r,*(i for i in range(6) if i!=r)):
            if j in chosen or not compatible[r,j]:continue
            ans=solve(r+1,chosen+[j])
            if ans is not None:return ans
        return None
    return solve(0,[])


def _suffix_possible(allowed,capacities):
    """Bipartite matching between remaining view tasks and physical rank slots."""
    slots=np.repeat(np.arange(6),capacities)
    if len(allowed)!=len(slots):return False
    occupancy=[-1]*len(slots)
    def put(job,visited):
        for j,r in enumerate(slots):
            if visited[j] or not allowed[job,r]:continue
            visited[j]=True
            if occupancy[j]==-1 or put(occupancy[j],visited):
                occupancy[j]=job
                return True
        return False
    return all(put(k,[False]*len(slots)) for k in np.argsort(np.sum(allowed,axis=1),kind="stable"))


def make_plan(table,indices,cfg,cards):
    """Returns kind and six rows of (canonical slot, view); no input is dropped."""
    if len(indices)!=24 or len(cards)!=6:raise ValueError("expected 24 windows and 6 ranks")
    rows=[table[idx] for idx in indices]
    shapes=[(int(r["t"]),int(r["n"])) for r in rows]
    sizes=[view_work(cfg,*s) for s in shapes]
    order=sorted(range(24),key=lambda i:-sizes[i]["joint"])
    tasks=[(i,k) for i in order[:6] for k in ("clean","masked")]+[(i,"joint") for i in order[6:]]
    tasks.sort(key=lambda j:-sizes[j[0]][j[1]])
    def permitted(r,task,fallback=False):
        i,k=task;t,n=shapes[i]
        bounds=cards[r]["limits"][k]
        if fallback:bounds=cards[r].get("fallback_joint_limits",bounds)
        return any(t<=x and n<=y for x,y in bounds)
    def effort(group):return sum(sizes[i][k] for i,k in group)
    def aligned(groups,fallback=False):
        valid=np.array([[all(permitted(r,j,fallback) for j in q) for q in groups] for r in range(6)])
        if valid.diagonal().all():return list(range(6))
        return _permutation(valid)
    groups=[[] for _ in range(6)];loads=np.zeros(6)
    for job in tasks:
        r=int(loads.argmin());groups[r].append(job)
        loads[r]=np.inf if len(groups[r])==5 else loads[r]+sizes[job[0]][job[1]]
    perm=aligned(groups)
    if perm is not None:
        return ("mixed" if perm==list(range(6)) else "mixed-swap"),[groups[i] for i in perm]
    native=[[(int(i),"joint") for i in row] for row in rank_offsets(table,indices,6,4,config=cfg)]
    def packed(jobs,per_rank,fallback=False):
        ok=np.asarray([[permitted(r,j,fallback) for r in range(6)] for j in jobs])
        remaining=np.full(6,per_rank,dtype=int);loads=np.zeros(6);groups=[[] for _ in range(6)]
        if not _suffix_possible(ok,remaining):return None
        for k,job in enumerate(jobs):
            for r in np.argsort(loads,kind="stable"):
                if not ok[k,r] or not remaining[r]:continue
                remaining[r]-=1
                if _suffix_possible(ok[k+1:],remaining):
                    groups[r].append(job);loads[r]+=sizes[job[0]][job[1]]
                    break
                remaining[r]+=1
            else:raise AssertionError("feasibility invariant failed")
        return groups
    native_order=aligned(native,fallback=True)
    if native_order is None:
        fitted=packed([(i,"joint") for i in order],4,fallback=True)
    else:
        fitted=[native[j] for j in native_order]
    fitted_mixed=packed(tasks,5)
    if fitted_mixed is not None and (fitted is None or max(map(effort,fitted_mixed))<=max(map(effort,fitted))):
        return "mixed-packed",fitted_mixed
    if fitted is None:raise RuntimeError("no qualified complete six-rank schedule")
    return "joint",fitted
