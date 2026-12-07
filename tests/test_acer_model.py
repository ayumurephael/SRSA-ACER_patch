"""Independent dense full-head oracle; no external weights, directories, or data."""
import copy
import math
from dataclasses import asdict,replace

import pytest
import torch
from torch.nn import functional as F
from shifted_attention import ACERConfig, SRSAACER
from shifted_attention.config import SlotACERConfig, config_from_checkpoint
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.model import SeedPool
from shifted_attention.attention import GaugeFixedKeyProjection, MultiHeadAttention


def example():
    g=torch.Generator().manual_seed(150)
    x=torch.randn(3,91,4,generator=g,dtype=torch.double)
    obs=torch.rand(x.shape,generator=g)>.2
    obs[2]=False
    obs[1,:,1]=False
    obs[:,9]=False
    obs[0,16:24]=False
    tm=1e10+torch.arange(91,dtype=torch.double).repeat(3,1)
    cn=torch.ones(3,4,dtype=torch.bool)
    rows=torch.ones(3,91,dtype=torch.bool);rows[1,87:]=False
    return x,obs,tm,cn,rows


def test_evidence_key_bias_is_an_exact_softmax_gauge():
    torch.manual_seed(212)
    legacy=SeedPool(32,4,2).double()
    canonical=SeedPool(32,4,2,gauge_fix_key_bias=True).double()
    # Test a nonzero shared key bias, not just the zero-value initialization.
    with torch.no_grad():legacy.attention.k_proj.bias.normal_(std=2)
    canonical.load_state_dict(legacy.state_dict(),strict=True)
    seen=torch.tensor([[True,True,False,True],[False]*4],dtype=torch.bool)
    a=torch.randn(2,4,32,dtype=torch.double,requires_grad=True)
    b=a.detach().clone().requires_grad_()
    original, fixed=legacy(a,seen),canonical(b,seen)
    torch.testing.assert_close(original,fixed,atol=4e-14,rtol=1e-13)
    probe=torch.randn_like(original)
    (original*probe).sum().backward(); (fixed*probe).sum().backward()
    torch.testing.assert_close(a.grad,b.grad,atol=4e-14,rtol=1e-13)
    assert canonical.attention.k_proj.bias.grad.count_nonzero().item()==0
    assert legacy.attention.k_proj.bias.grad.abs().max()<1e-13
    for name,p in legacy.named_parameters():
        torch.testing.assert_close(p.grad,dict(canonical.named_parameters())[name].grad,
                                   atol=1e-13,rtol=1e-12)


def test_time_self_attention_public_key_bias_gauge_only_in_acer():
    from shifted_attention import ModelConfig,SRSA
    torch.manual_seed(214)
    cfg=ACERConfig.fixture()
    fixed=SRSAACER(cfg).double().blocks[0].time_attention
    old=SRSA(ModelConfig.fixture()).blocks[0].time_attention
    assert isinstance(fixed.k_proj,GaugeFixedKeyProjection)
    assert not isinstance(old.k_proj,GaugeFixedKeyProjection)
    ref=MultiHeadAttention(cfg.stream_width,cfg.temporal_heads).double()
    with torch.no_grad():fixed.k_proj.bias.normal_(std=1.7)
    ref.load_state_dict(fixed.state_dict())
    x=torch.randn(2,7,cfg.stream_width,dtype=torch.float64,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    rx=torch.tensor([[True,True,False,True,True,True,True],[True]*7])
    kv=torch.tensor([[True,True,False,True,False,True,False],[False]*7])
    af=fixed(x,x,kv,rx); ar=ref(y,y,kv,rx)
    torch.testing.assert_close(af,ar,atol=4e-14,rtol=1e-13)
    u=torch.randn_like(af)
    (af*u).sum().backward();(ar*u).sum().backward()
    assert fixed.k_proj.bias.grad.count_nonzero()==0
    assert ref.k_proj.bias.grad.abs().max()<1e-13
    torch.testing.assert_close(x.grad,y.grad,rtol=1e-12,atol=1e-13)
    for key, par in fixed.named_parameters():
        torch.testing.assert_close(par.grad,dict(ref.named_parameters())[key].grad,rtol=1e-12,atol=1e-13)


def dense(mod,args):
    x,obs,tm,cn,rows=args
    tok,m,obs_pad,_=mod._tokenize_with_positions(*args)
    H=mod.encode(tok,m,m)
    b,n,p,d=H.shape
    h=mod.config.readout_heads
    ok=m.transpose(1,2).reshape(b*p,n)
    seeds=mod.evidence_pool(H.transpose(1,2).reshape(b*p,n,d),ok)
    E=mod.evidence_norm(mod.evidence_compress(seeds.reshape(b,p,-1)))
    E=torch.where(m.any(1)[...,None],E,0.)
    t_ok=obs_pad.any(1)[:,:x.shape[1]]
    a=torch.where(t_ok,mod.point_affine(E).flatten(1)[:,:x.shape[1]],0.)
    H0=mod.acer_qnorm(H)
    E0=mod.acer_enorm(E)
    q=mod.acer_q(H0).view(b,n,p,h,-1)
    k,v=[op(E0).view(b,p,h,-1) for op in (mod.acer_k,mod.acer_v)]
    pos=torch.arange(p,device=x.device)
    radius=mod.config.acer_radius
    lag=(pos[:,None]-pos[None]).clamp(-radius,radius)+radius
    e_ok=m.any(1)
    score=torch.einsum("bnuhd,bvhd->bnhuv",q,k)/math.sqrt(d//h)
    if isinstance(mod.config,SlotACERConfig):
        # Positive masses for modest FP64 fixture logits. Including every channel
        # here catches callers that discard rivals outside the model's channel tile.
        support=m[:,:,None,:,None] & e_ok[:,None,None,None,:]
        affinities=score.masked_fill(~support,-torch.inf).exp()
        mass=affinities.sum(1,keepdim=True)
        assigned=affinities / torch.where(mass>0,mass,1.0)
        weighted=assigned * mod.acer_lag[:,lag].exp()
        total=weighted.sum(-1,keepdim=True)
        aij=weighted / torch.where(total>0,total,1.0)
    else:
        safe=e_ok|((~e_ok.any(-1))[:,None] & (pos==0))
        aij=(score+mod.acer_lag[:,lag]).masked_fill(~safe[:,None,None,None,:],-torch.inf).softmax(-1)
    ctx=torch.einsum("bnhuv,bvhd->bnuhd",aij,v).reshape_as(H)
    H1=torch.where(m[...,None],H+mod.acer_out(mod.acer_gate(H0).sigmoid()*ctx),0.)
    H2=torch.where(m[...,None],H1+mod.acer_ff(mod.acer_ffnorm(H1)),0.)
    block=mod.root_score(H2).squeeze(-1)
    # Scalar slicing/loop defines empty rows independent of production masked LME.
    z=torch.stack([torch.stack([
        (block[row,i][m[row,i]].logsumexp(0)-m[row,i].sum().to(block.dtype).log()
         if m[row,i].any() else block[row,i].sum()*0.)
        for i in range(n)]) for row in range(b)])
    return a,z


@pytest.mark.parametrize("config_class",[ACERConfig,SlotACERConfig])
def test_whole_diagnostic_heads_equal_dense_oracle_and_backward(config_class):
    torch.manual_seed(3)
    cfg=replace(config_class.fixture(),acer_channel_tile=2,acer_query_tile=3)
    mod=SRSAACER(cfg).double()
    with torch.no_grad(): mod.acer_lag.normal_(std=.2)
    ref=copy.deepcopy(mod)
    args=example()
    out=mod(*args)
    a,z=dense(ref,args)
    for lhs,rhs in ((out["anomaly_logits"],a),(out["root_logits"],z)):
        torch.testing.assert_close(lhs,rhs,atol=1e-9,rtol=1e-8)
    ra=torch.randn_like(a);rz=torch.randn_like(z)
    ((out["anomaly_logits"]*ra).sum()+(out["root_logits"]*rz).sum()).backward()
    ((a*ra).sum()+(z*rz).sum()).backward()
    checked=0
    params=dict(ref.named_parameters())
    for name,par in mod.named_parameters():
        g=params[name].grad
        assert (g is None)==(par.grad is None),name
        if g is None: continue
        torch.testing.assert_close(par.grad,g,atol=1e-9,rtol=1e-8,msg=lambda msg:name+": "+msg)
        checked+=1
    assert checked>80 and torch.all(mod.acer_lag.grad.abs()>0)
    only=mod(*args,tasks="tsad")
    assert set(only)=={"anomaly_logits","anomaly_valid"}
    torch.testing.assert_close(only["anomaly_logits"],out["anomaly_logits"])
    assert not out["root_valid"][2].any() and torch.all(out["root_logits"][2]==0)
    assert not out["anomaly_valid"][2].any() and torch.all(out["anomaly_logits"][2]==0)


def test_direct_masked_reconstruction_and_removal():
    torch.manual_seed(5)
    cfg=ACERConfig.fixture()
    mod=SRSAACER(cfg).double().eval()
    x,obs,t,c,r=example()
    m=torch.zeros(3,4,12,dtype=torch.bool);m[0,0,1]=True
    out=mod(x,obs,t,c,r,m,reconstruction_only=True)
    collected=[]
    handle=mod.reconstructor.register_forward_hook(lambda _,a,result:collected.append(result))
    xp=x.clone();xp[0,8:16,0]+=5
    _=mod(x,obs,t,c,r,m,reconstruction_only=True)
    _=mod(xp,obs,t,c,r,m,reconstruction_only=True)
    handle.remove()
    assert collected[0].shape==(1,8)
    torch.testing.assert_close(collected[0],collected[1])
    y=x[0,8:16,0];meas=obs[0,8:16,0]
    torch.testing.assert_close(out["reconstruction_sse"],(collected[0][0,meas]-y[meas]).square().sum())
    out["reconstruction_sse"].backward()
    assert mod.mask_embedding.grad.abs().sum()>0 and mod.reconstructor[-1].weight.grad.abs().sum()>0
    assert mod.acer_q.weight.grad is None and mod.evidence_pool.seeds.grad is None
    assert mod(x,obs,t,c,r,torch.zeros_like(m),reconstruction_only=True)["reconstruction_sse"].item()==0
    with torch.device("meta"):
        large=SRSAACER()
    assert sum(p.numel() for p in large.parameters())==24260697
    assert sum(p.numel() for p in large.remove_reconstruction_head().parameters())==23731025


@pytest.mark.parametrize("config_class",[ACERConfig,SlotACERConfig])
def test_channel_equivariance_right_padding_and_root_gradient_paths(config_class):
    torch.manual_seed(4)
    mod=SRSAACER(config_class.fixture()).double().eval()
    x,obs,t,c,r=example()
    initial=mod(x,obs,t,c,r)
    order=[3,1,0,2]
    perm=mod(x[:,:,order],obs[:,:,order],t,c[:,order],r)
    torch.testing.assert_close(perm["anomaly_logits"],initial["anomaly_logits"])
    torch.testing.assert_close(perm["root_logits"],initial["root_logits"][:,order])
    extra=mod(F.pad(x,(0,1,0,17),value=float("nan")),F.pad(obs,(0,1,0,17)),
              F.pad(t,(0,17),value=float("nan")),F.pad(c,(0,1)),F.pad(r,(0,17)))
    torch.testing.assert_close(extra["root_logits"][:,:4],initial["root_logits"])
    torch.testing.assert_close(extra["anomaly_logits"][:,:91],initial["anomaly_logits"])
    initial["root_logits"].square().sum().backward()
    assert mod.evidence_pool.seeds.grad.abs().sum()>0 and mod.acer_gate.weight.grad.abs().sum()>0
    assert mod.point_affine.weight.grad is None and mod.reconstructor[0].weight.grad is None


@pytest.mark.parametrize("exported",[False,True])
@pytest.mark.parametrize("config_class",[ACERConfig,SlotACERConfig])
def test_load_checkpoint_strict_clean(tmp_path,exported,config_class):
    torch.manual_seed(9)
    m=SRSAACER(config_class.fixture()).eval()
    if exported:m.remove_reconstruction_head()
    x,obs,t,c,r=example();x=x.float()
    out=m(x,obs,t,c,r)
    path=tmp_path/"weights.pt"
    torch.save(dict(model_config=asdict(m.config),model=m.state_dict()),path)
    pred=Predictor(path,"cpu")
    assert isinstance(pred.model,SRSAACER) and not pred.model.config.aux_reconstruction
    y=pred.model(x,obs,t,c,r)
    for key in out:torch.testing.assert_close(y[key],out[key])


def test_versioned_normalization_mode_is_checked_before_loading_weights():
    legacy=asdict(ACERConfig.fixture())
    slot=asdict(SlotACERConfig.fixture())
    assert slot["architecture_id"] != legacy["architecture_id"]
    assert isinstance(config_from_checkpoint(slot),SlotACERConfig)
    historical={k:v for k,v in legacy.items() if k!="normalization_mode"}
    assert type(config_from_checkpoint(historical)) is ACERConfig
    for malformed in (dict(legacy,normalization_mode="slot_channel_time"),
                      dict(slot,normalization_mode="temporal_softmax"),
                      {k:v for k,v in slot.items() if k!="normalization_mode"}):
        with pytest.raises(ValueError):
            config_from_checkpoint(malformed)
