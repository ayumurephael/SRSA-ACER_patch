from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from shifted_attention import model as srsa_model
from shifted_attention.activation_policy import Rematerialize, activation_policy
from shifted_attention.config import ModelConfig
from shifted_attention.train import training_plan


def test_budget_and_shape_select_each_checkpoint_boundary():
    cfg=ModelConfig.for_system('F',stream_width=256)
    normal=(True,True,True)
    assert activation_policy(cfg,1,4,32,0)==normal
    assert activation_policy(cfg,1,4,32,2)==(False,False,False)
    assert activation_policy(cfg,1,32,128,2)==normal
    assert activation_policy(cfg,1,32,128,6)==(False,False,False)
    assert activation_policy(cfg,1,128,128,6)==(True,False,True)
    assert activation_policy(cfg,1,64,256,6)==normal
    assert activation_policy(cfg,1,64,128,12)==(False,False,False)
    assert activation_policy(cfg,1,128,128,20)==(False,False,False)
    assert activation_policy(cfg,1,128,1024,6)==normal
    assert activation_policy(cfg,2,4,32,6)==normal
    assert activation_policy(replace(cfg,stream_width=512),1,4,32,6)==normal


def test_global_rank_budget_configuration_remains_outside_data_contract():
    cfg=ModelConfig.for_system('F',stream_width=256)
    args=SimpleNamespace(steps=30000,global_batch=24,microbatch=1,eval_batch=1,warmup=3000,interval=8000,
                         workers=0,system='F',execution_profile='adaptive-remat-v1',activation_extra_gib=[6,0])
    assert training_plan(args,2,cfg)['activation_extra_gib_by_rank']==[6,0]
    args.activation_extra_gib=[2]
    assert training_plan(args,2,cfg)['activation_extra_gib_by_rank']==[2,2]
    args.activation_extra_gib=[2,0,3]
    with pytest.raises(ValueError,match='budget'):
        training_plan(args,2,cfg)


@pytest.mark.parametrize('policy',[Rematerialize(False,False,False),Rematerialize(True,False,True)])
def test_checkpoint_branches_bitwise_match_cpu_fp64(monkeypatch,policy):
    cfg=replace(ModelConfig.fixture(),blocks=2,checkpoint_blocks=True,checkpoint_decoder=True)
    torch.manual_seed(212)
    net=srsa_model.SRSA(cfg).double().train()
    values=torch.randn(1,25,4,dtype=torch.double)
    observed=torch.rand(1,25,4)>.15
    clock=torch.arange(25,dtype=torch.double)[None]
    channels=torch.ones(1,4,dtype=torch.bool)
    selection=torch.rand(1,4,4)<.4
    def run():
        net.zero_grad(set_to_none=True)
        x=values.detach().clone().requires_grad_()
        rng=torch.get_rng_state().clone()
        outputs=net(x,observed,clock,channels,reconstruction_mask=selection)
        loss=outputs['root_logits'].sum()+outputs['anomaly_logits'].sum()+outputs['reconstruction_sse']
        loss.backward()
        assert torch.equal(rng,torch.get_rng_state())
        return [t.detach().contiguous().reshape(-1).view(torch.uint8).clone()
                for t in [*outputs.values(),x.grad,*[p.grad for p in net.parameters()]]]
    orig=run()
    monkeypatch.setattr(srsa_model,'activation_policy',lambda *args:policy)
    for x,y in zip(orig,run(),strict=True):
        assert torch.equal(x,y)
