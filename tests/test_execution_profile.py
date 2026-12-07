from dataclasses import asdict, replace

import pytest
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.model import SRSA
from shifted_attention.train import check_checkpoint_contract, execution_config


def test_tiles_preserve_checkpoint_and_autograd():
    reference = replace(ModelConfig.fixture(), channel_chunk_size=1, time_chunk_size=2,
                        source_chunk_size=3, patch_chunk_size=1)
    wider = execution_config(reference, "wide-tiles-v1")
    allowed = {"channel_chunk_size", "time_chunk_size", "source_chunk_size", "patch_chunk_size"}
    assert {k for k, v in asdict(wider).items() if v != asdict(reference)[k]} == allowed
    assert execution_config(reference,"recipe") is reference
    contract = {"model_config": asdict(reference)}
    check_checkpoint_contract({"contract":contract}, contract)
    with pytest.raises(ValueError):
        check_checkpoint_contract({"contract":contract}, {"model_config":asdict(wider)})
    torch.manual_seed(17)
    small = SRSA(reference).double().train()
    big = SRSA(wider).double().train()
    big.load_state_dict(small.state_dict(),strict=True)
    b,t,n=1,4*reference.patch_width+1,4
    data=torch.randn(b,t,n,dtype=torch.float64)
    seen=torch.rand(b,t,n)>0.2
    seen[:,:,3]=False
    channels=torch.ones(b,n,dtype=torch.bool)
    rows=torch.ones(b,t,dtype=torch.bool)
    clock=torch.arange(t,dtype=torch.float64).unsqueeze(0)
    mask=torch.zeros(b,n,5,dtype=torch.bool)
    mask[:,0,1:3]=True
    mask[:,1,:]=True

    def evaluate(model):
        out=model(data,seen,clock,channels,rows,reconstruction_mask=mask)
        objective=out["root_logits"].sum()+out["anomaly_logits"].sum()+out["reconstruction_sse"]
        objective.backward()
        return out

    a,big_out=evaluate(small),evaluate(big)
    for key,value in a.items():
        torch.testing.assert_close(value,big_out[key],rtol=1e-6,atol=2e-6)
    for p,q in zip(small.parameters(),big.parameters(),strict=True):
        torch.testing.assert_close(p.grad,q.grad,rtol=3e-5,atol=1e-5)
