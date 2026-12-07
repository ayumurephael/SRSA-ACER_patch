"""Optional smaller production preset and its bounded-time training protocol."""
from dataclasses import asdict
import json
from itertools import islice
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.data import DTYPE, selection_subset
from shifted_attention.model import SRSA
from shifted_attention.train import RankIndices, canonical_visits, rank_offsets


def test_width_and_checkpoint_layout():
    full = ModelConfig.for_system("F")
    assert full == ModelConfig() == ModelConfig.from_checkpoint(asdict(full))
    compact = ModelConfig.for_system("F",stream_width=256)
    assert asdict(compact) == {**asdict(full),"stream_width":256,"route_dim":32}
    with torch.device("meta"):
        big, small = SRSA(full), SRSA(ModelConfig.from_checkpoint(asdict(compact)))
    assert sum(p.numel() for p in big.parameters()) == 117_868_227
    assert sum(p.numel() for p in small.parameters()) == 29_509_059
    layer = small.blocks[0].channel_attention
    assert len(small.blocks)==8 and (layer.heads,layer.slots,layer.head_dim)==(8,2,32)
    assert layer.route_q.weight.shape==(512,256) and layer.gate_proj.weight.shape==(256,256)
    assert small.unpatch.weight.shape==(4096,512)
    with pytest.raises(ValueError):
        ModelConfig.for_system("F",stream_width=250)
    with pytest.raises(ValueError):
        ModelConfig.for_system("H512",stream_width=256)


def test_selection_is_seed_and_file_order_independent():
    table = np.zeros(100,DTYPE)
    for i,row in enumerate(table):
        row["id"] = f"{i:032x}"
        row["n"] = 1 if i<50 else 16
        row["k"] = i%3
        row["mode"] = i%4
        row["family"] = i%4
    selection = np.arange(0,100,2)
    first,meta=selection_subset(table,selection,20)
    second,other=selection_subset(table[::-1],99-selection[::-1],20)
    assert meta==other and len(meta["window_ids"])==20 and meta["source_windows"]==50
    assert np.array_equal(table["id"][first],table[::-1]["id"][second])
    assert not set(first)-set(selection)


def test_six_rank_assignments_and_actual_receipts():
    table=np.zeros(24,DTYPE)
    table["n"]=np.resize([1,4,8,16,32,64,128],24)
    table["il"]=np.resize([3500,12400,37600,150000],24)
    expected=[[11,9,8,16],[19,1,4,0],[3,7,12,17],[23,15,18,5],[6,20,10,14],[13,2,22,21]]
    assert rank_offsets(table,np.arange(24),6,4).tolist()==expected
    assert rank_offsets(table[np.zeros(24,dtype=int)],np.arange(24),6,4).tolist()==[
        [i,i+6,i+12,i+18] for i in range(6)]
    # Thirty ordinals over a seven-row corpus cover several boundaries. Independently
    # stitch together actual rank reads and compare with the original sampler group by group.
    tiny=table[:7]
    def visits(rank,start,balanced):
        iterator=iter(RankIndices(tiny,17,30,start,rank,3,2,balance=balanced))
        return list(islice(iterator,2*(30-start)//6))
    physical=np.stack([np.array(visits(r,0,True)).reshape(-1,2,2) for r in range(3)],axis=1).reshape(-1,6,2)
    plain=np.stack([np.array(visits(r,0,False)).reshape(-1,2) for r in range(3)],axis=1).reshape(-1)
    canonical,slots=canonical_visits(physical,0)
    assert np.array_equal(canonical,plain)
    assert np.array_equal(physical[np.arange(5)[:,None],slots.reshape(5,6),0],np.arange(30).reshape(5,6))
    for r in range(3):
        assert visits(r,12,True)==visits(r,0,True)[4:]
    physical[1,1,0]=physical[1,0,0]
    with pytest.raises(ValueError,match="ordinals"):
        canonical_visits(physical,0)


def test_recover_without_prior_selection_and_finalize_deferred(tmp_path):
    dataset = os.environ.get("SSTER_INTEGRATION_DATA")
    if not dataset:
        pytest.skip("SSTER_INTEGRATION_DATA not configured")
    cmd=[sys.executable,"-m","shifted_attention.train","--fixture","--device","cpu","--workers","0",
         "--dataset",dataset,"--steps","2","--global-batch","4","--warmup","1","--interval","2",
         "--recovery-interval","1","--selection-windows","8","--no-checkpoint-decoder"]
    first, restarted = tmp_path/"reference",tmp_path/"restarted"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    def launch(out, *args):
        subprocess.run([*cmd,"--output",str(out),*args],env=env,check=True,timeout=240)
    launch(first,"--defer-final-evaluation")
    assert not (first/"complete.json").exists() and not (first/"synthetic-test.json").exists()
    assert not (first/"selection-000001.json").exists()
    recovery=torch.load(first/"step-000001.pt",map_location="cpu",weights_only=False)
    assert recovery["checkpoint_kind"]=="recovery" and recovery["selection"] is None
    assert recovery["best_score"] is None
    before=torch.load(first/"best.pt",map_location="cpu",weights_only=False)
    assert before["step"]==2 and before["checkpoint_kind"]=="selection"
    restarted.mkdir()
    shutil.copyfile(first/"step-000001.pt",restarted/"latest.pt")
    launch(restarted,"--resume")
    after=torch.load(restarted/"best.pt",map_location="cpu",weights_only=False)
    assert np.array_equal(before["consumed_indices"],after["consumed_indices"])
    assert all(torch.equal(t,after["model"][k]) for k,t in before["model"].items())
    launch(first,"--resume")
    assert json.loads((first/"training-complete.json").read_text())["final_evaluation"]=="complete"
    for name in ("complete.json","selection-subset.json","calibration.json","synthetic-test.json"):
        assert json.loads((first/name).read_text()) == json.loads((restarted/name).read_text())
