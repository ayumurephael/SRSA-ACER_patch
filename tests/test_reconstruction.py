import hashlib

import pytest
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.model import ShiftedAttentionModel
from shifted_attention.train import reconstruction_coordinates
from shifted_attention.evaluation.inference import Predictor


def test_second_forward_keeps_clean_heads_and_masked_values_private(tmp_path):
    torch.manual_seed(27)
    cfg=ModelConfig.fixture()
    m=ShiftedAttentionModel(cfg)
    v=torch.randn(1,16,3)
    obs=torch.ones_like(v,dtype=torch.bool)
    obs[0,2,0]=False
    times=torch.arange(16,dtype=torch.float64)[None]
    channels=torch.ones(1,3,dtype=torch.bool)
    rows=torch.ones(1,16,dtype=torch.bool)
    mask=torch.zeros((1,3,2),dtype=torch.bool)
    mask[0,0,0]=True
    inputs=(v,obs,times,channels,rows)
    masked=m(*inputs,reconstruction_mask=mask)
    plain=m(*inputs)
    torch.testing.assert_close(masked["root_logits"],plain["root_logits"])
    torch.testing.assert_close(masked["anomaly_logits"],plain["anomaly_logits"])
    masked["reconstruction_sse"].backward()
    assert m.mask_embedding.grad is not None and m.mask_embedding.grad.abs().sum()>0
    assert m.reconstructor[0].weight.grad.abs().sum()>0
    perturbed=v.clone()
    perturbed[~obs]=10000
    torch.testing.assert_close(masked["reconstruction_sse"],m(perturbed,*inputs[1:],
                               reconstruction_mask=mask)["reconstruction_sse"])
    m.zero_grad(set_to_none=True)
    empty=m(*inputs,reconstruction_mask=torch.zeros_like(mask))["reconstruction_sse"]
    empty.backward()
    assert empty.item()==0 and m.reconstructor[-1].weight.grad is not None
    path=tmp_path/"aux.pt"
    torch.save({"model_config":cfg.__dict__,"model":m.state_dict()},path)
    inference=Predictor(path,"cpu").model
    assert not hasattr(inference,"mask_embedding")
    torch.testing.assert_close(inference(*inputs)["anomaly_logits"],plain["anomaly_logits"])


def test_mask_rng_and_global_denominator_ignore_padding():
    obs=torch.ones(1,37,11,dtype=torch.bool)
    obs[0,:,2]=False
    batch=dict(observed=obs,row_valid=torch.ones(1,37,dtype=torch.bool),
               channel_valid=torch.ones(1,11,dtype=torch.bool),index=torch.tensor([291]))
    small,n=reconstruction_coordinates(batch,8,17,[0],[291])
    batch["observed"]=torch.nn.functional.pad(obs,(0,5,0,29))
    batch["row_valid"]=torch.nn.functional.pad(batch["row_valid"],(0,29))
    batch["channel_valid"]=torch.nn.functional.pad(batch["channel_valid"],(0,5))
    padded,k=reconstruction_coordinates(batch,8,17,[0],[291])
    assert n==k and n>0 and torch.equal(padded[:,:11,:5],small)
    assert not padded[:,11:].any() and not padded[:,:,5:].any() and not small[:,2].any()

def test_canonical_channel_mask_restores_last_visible_and_reorders():
    batch=dict(observed=torch.ones(1,3,2,dtype=torch.bool),row_valid=torch.ones(1,3,dtype=torch.bool),
               channel_valid=torch.ones(1,2,dtype=torch.bool),canonical_channel_id=torch.tensor([[81,27]]))
    batch["observed"][0,1:,0]=False
    found_restore = False
    for case in range(32):
        m,n,stats = reconstruction_coordinates(batch,1,17,[1],[case],report=True)
        assert not m[0,0].any() and not m[0,1].all()
        assert n==m.sum() and n==stats[0]-stats[1]
        found_restore |= stats[1].item()>0
        for i,chan in enumerate((81,27)):
            g=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(
                f"srsa-mask-v1|17|1|{case}|{chan}".encode()).digest()[:8],"little"))
            size=1 if i==0 else 3
            expected=torch.rand(size,generator=g)<.15
            if expected.all():
                expected[torch.randint(size,(1,),generator=g)]=False
            assert torch.equal(m[0,i,:size],expected)
        perm=torch.tensor([1,0])
        b2={**batch,"observed":batch["observed"][:,:,perm],"canonical_channel_id":batch["canonical_channel_id"][:,perm]}
        match,num=reconstruction_coordinates(b2,1,17,[1],[case])
        assert torch.equal(m[:,perm],match) and num==n
    assert found_restore


def test_task_reduction_with_missing_supervision_and_empty_shard():
    from shifted_attention.train import scaled_loss,task_weights
    valid=(torch.tensor([[True,False]]),torch.tensor([[False,True,True]]))
    root=torch.tensor([[.2,.8]],requires_grad=True)
    point=torch.tensor([[0.,-.3,.4]],requires_grad=True)
    rec=torch.tensor(9.,requires_grad=True)
    b=dict(R=torch.tensor([[1.,float("nan")]]),Y=torch.tensor([[float("nan"),1.,0.]]))
    output=dict(root_logits=root,anomaly_logits=point,reconstruction_sse=rec)
    weights=task_weights(torch.tensor([3,8,9]),2)
    loss,sub=scaled_loss(output,b,valid,weights)
    loss.backward()
    torch.testing.assert_close(rec.grad,torch.tensor(2/9))
    assert torch.isfinite(sub).all() and root.grad[0,1]==0 and point.grad[0,0]==0
    weights=task_weights(torch.tensor([0,8,0]),1)
    loss,_=scaled_loss(output,b,tuple(torch.zeros_like(v) for v in valid),weights)
    assert loss==0 and loss.requires_grad
