import hashlib
from itertools import product
import numpy as np
import pytest
from shifted_attention.config import ModelConfig
from shifted_attention.view_schedule import make_plan,policy_digest,admit_devices,_suffix_possible,KINDS
from shifted_attention.view_receipt import audit_update,pack_receipt,verify_resume,counters

CFG=ModelConfig.for_system("F",stream_width=256)
def cards():
    return [dict(device_uuid=f"test-{k}",minimum_free_mib=8000,evidence="fixture",limits={m:[(8192,128)] for m in KINDS}) for k in range(6)]

def table():
    rows=np.zeros(24,dtype=[("t","<i4"),("n","<i4")])
    rows["n"]=[1,4,8,16,32,64,128,4]*3
    rows["t"]=[8192,4096,2048,1024,512,256]*4
    return rows

def observation(plan,ids,offset=0):
    return [[(offset+i,int(ids[i]),m,hashlib.sha256(str(offset+i).encode()).hexdigest()) for i,m in row] for row in plan]

def test_mixed_ledger_corruption_and_resume():
    ids=np.arange(24)[::-1];ts=table();card=cards();policy=policy_digest(card)
    name,pl=make_plan(ts,ids,CFG,card)
    assert name=="mixed" and all(len(x)==5 for x in pl)
    observed=observation(pl,ids)
    idx,addr=audit_update(0,ids,pl,observed)
    assert np.sum(addr[:,0]==addr[:,1])==18
    receipt=pack_receipt(policy,idx,addr,[0]);assert verify_resume(receipt,policy,ids,1,24,24)==24
    with pytest.raises(ValueError):verify_resume(receipt,policy,ids,1,30,30)
    with pytest.raises(ValueError):verify_resume(receipt,"new",ids,1,24,24)
    receipt["addresses"][0,0]^=1
    with pytest.raises(ValueError):verify_resume(receipt,policy,ids,1,24,24)
    slot=next(i for i in range(24) if addr[i,0]!=addr[i,1]);rank,pos=divmod(int(addr[slot,1]),5)
    observed[rank][pos]=(*observed[rank][pos][:3],"e"*64)
    with pytest.raises(ValueError):audit_update(0,ids,pl,observed)

def test_per_mode_counters():
    args=(2048,32,2048,32,2048,384,48,CFG)
    joint=counters("joint",*args);clean=counters("clean",*args);masked=counters("masked",*args)
    for k in joint.keys()-{"extra_tokenizer_forward_gemm_flops"}:assert joint[k]==clean[k]+masked[k]
    assert clean["masked_scalars"]==0 and masked["training_windows"]==0 and masked["extra_tokenizer_forward_gemm_flops"]>0

def test_multi_rank_caps_and_fallback():
    ids=np.arange(24);ts=table();c=cards()
    for r in (3,4,5):
        c[r]["limits"]["clean"]=[];c[r]["limits"]["masked"]=[]
    kind,pl=make_plan(ts,ids,CFG,c)
    for r,jobs in enumerate(pl):
        for i,m in jobs:
            t,n=ts[i];assert any(t<=tt and n<=nn for tt,nn in c[r]["limits"][m])
    for card in c:card["limits"]["clean"]=[];card["limits"]["masked"]=[]
    kind,pl=make_plan(ts,ids,CFG,c);assert kind=="joint" and all(len(x)==4 for x in pl)
    for card in c:card["limits"]["joint"]=[]
    with pytest.raises(RuntimeError):make_plan(ts,ids,CFG,c)
    for card in c:card["fallback_joint_limits"]=[(8192,128)]
    assert make_plan(ts,ids,CFG,c)[0]=="joint"
    with pytest.raises(RuntimeError):admit_devices(c,{row["device_uuid"]:100 for row in c})

def test_capacity_matching_against_exhaustive_small_graphs():
    for bits in product([False,True],repeat=6):
        possible=np.asarray(bits).reshape(3,2)
        allowed=np.pad(possible,((0,0),(0,4)),constant_values=False)
        cap=[1,2,0,0,0,0]
        truth=any(all(possible[k,r] for k,r in enumerate(a)) and a.count(0)==1 for a in product(range(2),repeat=3))
        assert _suffix_possible(allowed,cap)==truth
